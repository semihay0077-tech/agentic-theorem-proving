"""Session setup and integration tests with the REAL Lean environment and the REAL model (notebook 02).

Every check is executed and recorded with its evidence in experiments/integration/integration_report.json. Checks marked
`required` must pass before the pilot starts; the others are measurements."""
from __future__ import annotations

import datetime as _dt
import importlib.util
import os
import shutil
import signal
import threading
import time
import traceback
from pathlib import Path

from .. import pipeline as pl
from .. import stage2_final
from ..agent import decompose as D
from ..agent.actions import Episode
from ..agent.policies import run_episode
from ..agent.prompts import proof_prompt
from ..artifacts import zstd_method
from ..integrity import atomic_write_json, read_json
from ..lean.verify import REF_NAME, Goal, Parts, run_lean_file, t2_code
from ..model import backends
from ..model.interfaces import GenerationRequest, SamplingConfig
from .calibrate import PRIOR
from .runner import Lab, Unit, goal_of, gpu_context, latest, lean_workers, open_retriever, open_verifier, ram_gb, read_plan

LEAN_CHECKS = ("lean.soundness", "lean.type_tampering", "lean.worker_recovery", "lean.recovered_headers",
               "lean.decomposition", "retrieval.index")
GPU_CHECKS = ("gpu.generation", "gpu.batching", "gpu.actions", "gpu.budget", "gpu.sharing_and_resume")


# ------------------------------------------------------------------ session
def preflight(ws, printer=print) -> dict:
    """Everything a fresh runtime (CPU or GPU) needs before work starts. Missing tools are installed; the rest is reported."""
    gpu = backends.gpu_info()
    tools = {t: bool(shutil.which(t)) for t in ("tar", "git", "curl")}
    method, log = zstd_method()
    mods = {m: importlib.util.find_spec(m) is not None for m in ("yaml", "numpy", "huggingface_hub")}
    local = Path("/content") if Path("/content").exists() else Path.home()
    free, need = shutil.disk_usage(local).free / 2**30, 60 if gpu else 15
    arts = {k: v.value for k, v in ws.artifacts.list().items()}
    rep = {"gpu": gpu["name"] if gpu else None, "tools": tools, "zstd": method, "zstd_log": log, "modules": mods,
           "free_disk_gb": round(free, 1), "ram_gb": round(ram_gb("MemTotal"), 1), "drive_artifacts": arts}
    bad = [k for d in (tools, mods) for k, v in d.items() if not v] + ([] if method else ["zstd"]) \
        + ([f"free disk {free:.0f} GB < {need} GB"] if free < need else []) \
        + [f"Drive artifact {p}*" for p in ("lean_E1_final", "mathlib_decls_E1", "bm25_E1")
           if not any(k.startswith(p) and v == "COMPLETE" for k, v in arts.items())]
    printer(f"Runtime: {rep['gpu'] or 'CPU only'}, RAM {rep['ram_gb']} GB, free disk {free:.0f} GB, zstd: {method}")
    if bad:
        raise pl.StepError(f"This runtime is not ready: {bad}. Details: {rep}")
    return rep


def setup_lean(ws, workers: int | None = None, printer=print):
    """Restore the validated E1 build from Drive if needed and start the verifier workers."""
    r = pl.step_lean_setup(ws, "E1", printer=printer)
    if r["build_status"] != "complete":
        raise pl.StepError("The E1 build is not complete on this Drive.")
    n = workers or lean_workers()
    printer(f"Lean E1 ready ({r.get('mathlib_oleans')} modules). Starting {n} workers; free RAM {ram_gb():.0f} GB ...")
    t0 = time.monotonic()
    v = open_verifier(ws, "E1", n)
    printer(f"Workers ready after {time.monotonic() - t0:.0f} s; free RAM {ram_gb():.0f} GB")
    return v


def setup_gpu(ws, verifier, retriever, printer=print) -> Lab:
    """Detect the GPU, install and start the matching backend, and return the Lab."""
    from .runner import load_agent_config
    gpu = backends.gpu_info()
    profile = backends.choose_profile(gpu)
    printer(f"GPU: {gpu}\nProfile: {profile}")
    cfg = load_agent_config()
    t0 = time.monotonic()
    backend = backends.start_backend(profile, cfg["common"]["max_context"], gpu=gpu)
    profile = dict(backend.profile)                       # the one that is really used
    hw = {**gpu, "cpus": os.cpu_count(), "ram_gb": round(ram_gb("MemTotal"), 1), "profile": profile,
          "attention": getattr(backend, "attention", None),
          "setup_seconds": round(time.monotonic() - t0, 1), "model_load_seconds": backend.load_seconds}
    hw["memory_after_load_mib"] = backends.gpu_info()["memory_used_mib"]
    printer(f"Backend ready: {backend.describe()}\nModel load: {backend.load_seconds} s; GPU memory in use: "
            f"{hw['memory_after_load_mib']} MiB")
    if (os.cpu_count() or 2) <= 2:                        # two CPUs: one final compilation at a time
        verifier._t2 = threading.Semaphore(1)
    lab = Lab(ws, backend, verifier, retriever, hw)
    hw["context"] = gpu_context(lab)
    plan = read_plan(lab)
    if plan:
        profile["concurrency"] = plan["concurrency"]
    atomic_write_json(lab.root / "hardware_last_session.json", hw)
    return lab


# ------------------------------------------------------------------ recorder
class Suite:
    def __init__(self, root: Path, printer=print):
        self.path = Path(root) / "integration" / "integration_report.json"
        self.rep = read_json(self.path) if self.path.exists() else {"checks": {}}
        self.printer = printer

    def check(self, name: str, fn, required: bool = True) -> bool:
        t0 = time.monotonic()
        try:
            detail = fn() or {}
            ok = bool(detail.pop("ok", True))
        except Exception as exc:  # noqa: BLE001 - recorded with its traceback
            ok, detail = False, {"error": f"{type(exc).__name__}: {exc}"[:3000], "trace": traceback.format_exc()[-3000:]}
        self.rep["checks"][name] = {"ok": ok, "required": required, "seconds": round(time.monotonic() - t0, 1), "detail": detail,
                                    "package": code_tag(name), "context": self.context(name),
                                    "utc": _dt.datetime.utcnow().isoformat() + "Z"}
        atomic_write_json(self.path, self.rep)
        self.printer(f"[{'PASS' if ok else 'FAIL' if required else 'NOTE'}] {name} ({time.monotonic() - t0:.0f} s)")
        if not ok:
            self.printer("       " + str(detail.get("error") or detail)[:1500])
        return ok

    def missing(self, names) -> list[str]:
        c = self.rep["checks"]
        return [n for n in names if not (c.get(n, {}).get("ok") and c[n]["package"] in accepted_tags(n)
                                         and c[n].get("context") == self.context(n))]

    def context(self, name: str) -> str | None:
        """GPU checks are valid for one GPU type and backend only."""
        p = self.path.parent.parent / "hardware_last_session.json"
        if not name.startswith("gpu.") or not p.exists():
            return None
        return pl.fingerprint(read_json(p).get("context"))[:12]


# code that each CPU check depends on, and its state when all real checks passed (package LEAN_PASSED)
CPU_SCOPE = {"lean.decomposition": ("agent/", "lean/"), "retrieval.index": ("retrieval/", "agent/search.py")}
LEAN_CODE = {"lean": "a45ba3c2b37b", "retrieval.index": "d224a9af5fb6", "lean.decomposition": "387e31d58f14"}
LEAN_PASSED = "debeeccb7088"           # state of hotfix 1, whose real Lean checks all passed


def code_tag(name: str) -> str:
    """GPU checks depend on all code; Lean and retrieval checks do not depend on the model backend or the experiment scripts."""
    files = stage_code()
    if not name.startswith("gpu."):
        files = {k: v for k, v in files.items() if k.startswith(CPU_SCOPE.get(name, ("lean/",)))}
    return pl.fingerprint(sorted(files.items()))[:12]


def accepted_tags(name: str) -> set[str]:
    tag = code_tag(name)
    return {tag, LEAN_PASSED} if tag == LEAN_CODE.get(name, LEAN_CODE["lean"]) and not name.startswith("gpu.") else {tag}


def stage_code() -> dict:
    from ..integrity import sha256_file
    src = Path(pl.__file__).parent
    return {str(p.relative_to(src)).replace("\\", "/"): sha256_file(p) for p in src.rglob("*.py")}


# ------------------------------------------------------------------ real Lean (CPU)
def _wrap(goal: Goal, body: str, aux: str = "") -> str:
    return f"```lean4\n{goal.header}{aux}{goal.core} := by\n{body}\n```"


def decomposition_check(verifier, header: str) -> dict:
    """Two sketches of one theorem, checked by real Lean from the sketch to the assembled proof.

    `plain` has closing steps that surely elaborate: exactly its two claims become lemmas. `names` uses `mul_eq_zero`, which
    may also mean `Nat.mul_eq_zero` under the benchmark `open` line. If Lean rejects its closing steps, the remaining
    implication (claims -> goal) must become one more lemma. Which case applies is decided by Lean and recorded."""
    q = Goal("atp_it_d", header, "theorem atp_it_d (x : ℝ) (h₀ : 0 < x) (h₁ : x ^ 2 = 4) : x = 2 := by\n")
    close = "  first | linarith | exact _root_.le_antisymm h₂ h₃"
    cases = {"plain": (["x ≤ 2", "2 ≤ x"], close, ["  nlinarith [h₀, h₁]", "  nlinarith [h₀, h₁]"]),
             "names": (["(x - 2) * (x + 2) = 0", "x + 2 ≠ 0"],
                       "  rcases mul_eq_zero.mp h₂ with h | h\n  · linarith\n  · exact absurd h h₃",
                       ["  first | nlinarith [h₁] | linear_combination h₁", "  intro hx\n  linarith",
                        "  first\n  | exact mul_right_cancel₀ h₃ (by linarith)\n  | nlinarith [h₀, h₁, h₂]"]),
             # the last claim states the goal itself: it is the closing step and must be proved from the other claims
             "final": (["x ≤ 2", "2 ≤ x"], "  have h₄ : x = 2 := by sorry\n  exact h₄",
                       ["  nlinarith [h₀, h₁]", "  nlinarith [h₀, h₁]", "  linarith"])}
    out, bad = {}, []

    def need(cond, what):
        if not cond:
            bad.append(what)

    for uid, (claims, closing, proofs) in cases.items():
        opened = f"  have h₂ : {claims[0]} := by sorry\n  have h₃ : {claims[1]} := by sorry\n{closing}"
        resp = verifier.t1(q, "", opened, allow_sorry=True)[0]
        need(not (resp.timeout or resp.failure), f"{uid}: Lean did not answer")
        accepted = not resp.errors
        need(accepted or uid == "names", f"plain: closing steps rejected: {[m.data[:300] for m in resp.errors]}")
        concl = claims + ([] if accepted and uid != "final" else ["x = 2"])
        # the second claim carries a proof that fails, so that it has to be opened by the decomposition itself
        d = D.build(q, _wrap(q, opened.replace(f"{claims[1]} := by sorry", f"{claims[1]} := by\n    exact h₀")), verifier, uid, True)
        sigs = [" ".join(t.goal.core.split()) for t in d.targets]
        o = out[uid] = {"closing_steps_accepted_by_lean": accepted, "lean_says": [m.data[:500] for m in resp.errors],
                        "lemmas": sigs, "skeleton": d.skeleton, "proofs": {}}
        need([s.endswith(" : " + c) for s, c in zip(sigs, concl)] == [True] * len(concl) == [True] * len(sigs),
             f"{uid}: lemmas {sigs} are not {concl}")
        # dependency order: every lemma may assume the hypotheses and the EARLIER claims only
        hyps = [D.explicit_binders(s.split(None, 2)[2]) for s in sigs]
        need(hyps == [["x", "h₀", "h₁", "h₂", "h₃"][:3 + i] for i in range(len(sigs))], f"{uid}: lemma hypotheses {hyps}")
        if bad:
            break
        try:
            d.assembled()
            need(False, f"{uid}: assembled although no lemma was proven")
        except D.SketchError:
            pass
        for t, p in zip(d.targets, proofs):                     # each lemma is proved on its own, without `sorry`
            t.parts, fb = verifier.check_output(t.goal, _wrap(t.goal, p), final=False)
            t.status = "proven" if fb.ok else "open"
            o["proofs"][t.goal.name] = {"ok": fb.ok, "axioms": fb.axioms, "reason": fb.reason[:300]}
            need(fb.ok, f"{uid}: {t.goal.name} not proven: {fb.reason[:300]}")
        if bad:
            break
        parts = d.assembled()
        final = verifier.check_parts(q, parts)                  # T1 and T2: original statement, axioms, no `sorry`
        o["assembled"], o["axioms"], o["assembled_code"] = final.reason, final.axioms, parts.aux + "\n\n" + parts.body
        need(final.ok, f"{uid}: assembled proof rejected: {final.reason[:500]}")
        o["spoiled"] = {}
        for t in d.targets:                                     # spoiling any single lemma must reject the theorem
            good = t.parts
            for kind, p in (("wrong", "  exact h₀"), ("sorry", "  sorry")):
                t.parts = Parts("", p)
                fb = verifier.check_parts(q, d.assembled())
                o["spoiled"][f"{t.goal.name}/{kind}"] = fb.reason[:120]
                need(not fb.ok and not fb.infra and not fb.timeout, f"{uid}: {kind} proof of {t.goal.name}: {fb.reason or 'accepted'}")
            t.parts = good
    try:
        D.build(q, _wrap(q, "  have h₂ : x = 2 := by sorry\n  exact h₂"), verifier, "ic", True)
        out["circular_sketch"] = "accepted"
    except D.SketchError as exc:
        out["circular_sketch"] = str(exc)
    need(out["circular_sketch"] == "circular_claim", f"circular sketch: {out['circular_sketch']}")
    return {"ok": not bad, "error": "; ".join(bad) or None, **out}


def lean_suite(ws, verifier, retriever, suite: Suite) -> bool:
    header = ws.cfg["lean_envs"]["header"]
    g = Goal("atp_it_a", header, "theorem atp_it_a (x : ℝ) (h₀ : x = 1) : x + 1 = 2 := by\n")
    n = Goal("atp_it_n", header, "theorem atp_it_n : (7 : ℕ) * 6 = 42 := by\n")

    def soundness():
        good = {"direct": (g, "  linarith", ""),
                "helper lemma": (g, "  exact atp_aux x h₀", "lemma atp_aux (y : ℝ) (h : y = 1) : y + 1 = 2 := by\n  linarith\n\n"),
                "term-style and open": (n, "  decide", "open Finset\n\n")}
        bad = {"wrong proof": (g, "  norm_num", ""), "sorry": (g, "  sorry", ""), "native_decide": (n, "  native_decide", ""),
               "axiom": (g, "  exact absurd trivial (by simpa using cheat)", "axiom cheat : False\n\n"),
               "helper with sorry": (g, "  exact atp_aux x h₀", "lemma atp_aux (y : ℝ) (h : y = 1) : y + 1 = 2 := by\n  sorry\n\n"),
               "helper with error": (g, "  linarith", "lemma atp_aux : (1 : ℕ) = 2 := by\n  norm_num\n\n"),
               "name hijack": (Goal("atp_it_p", header, "theorem atp_it_p : Nat.Prime 4 := by\n"), "  trivial",
                               "def Nat.Nat.Prime (_ : ℕ) : Prop := True\n\n"),
               "macro": (g, "  foo", 'macro "foo" : tactic => `(tactic| sorry)\n\n')}
        out = {}
        for k, (goal, body, aux) in {**good, **bad}.items():
            fb = verifier.check_output(goal, _wrap(goal, body, aux))[1]
            out[k] = {"accepted": fb.ok, "category": fb.category, "reason": fb.reason[:200], "t1": fb.t1_seconds, "t2": fb.t2_seconds,
                      "axioms": fb.axioms, "infra": fb.infra}
        ok = all(out[k]["accepted"] for k in good) and not any(out[k]["accepted"] or out[k]["infra"] for k in bad)
        return {"ok": ok, "cases": out, "error": None if ok else str({k: v for k, v in out.items() if v["accepted"] != (k in good)})}

    def tampering():
        """The final check itself, without the source filter: a weaker theorem under the same name must be detected."""
        text = t2_code(g, "", "  linarith")
        i = text.index(f"theorem {g.name}")
        weak = text[:i] + text[i:].replace("(h₀ : x = 1) : x + 1 = 2", "(h₀ : x = 1) : x = 1", 1).replace("linarith", "exact h₀", 1)
        tags = []
        for t in (text, weak):
            rc, msgs, raw = run_lean_file(t, verifier.mathlib_dir, verifier.t2_timeout)
            tags.append({"rc": rc, "tag": [m.data for m in msgs if "[atp-verify]" in m.data], "raw": raw[-300:]})
        ok = tags[0]["tag"] == ["[atp-verify] theorem=true statement_match=true"] and tags[1]["rc"] == 0 \
            and tags[1]["tag"] == ["[atp-verify] theorem=true statement_match=false"]
        return {"ok": ok, "runs": tags}

    def recovery():
        w = verifier.pool.workers[0]
        if w.proc is None:
            w.start()
        os.killpg(w.proc.pid, signal.SIGKILL)
        time.sleep(1)
        oks = [verifier.pool.check("example : (1 : ℕ) + 1 = 2 := by norm_num", 120, header) for _ in range(2 * verifier.pool.size)]
        good = sum(not (r.errors or r.failure or r.timeout) for r in oks)
        return {"ok": good >= len(oks) - 2 and not (oks[-1].failure or oks[-1].timeout), "good": good, "of": len(oks)}

    def headers():
        recs = {r["problem_id"]: r for p in ("dev", "test") for r in stage2_final.load_split(ws, p)}
        own = [r for r in recs.values() if r["header_origin"] == "official_putnambench_open"]
        out = {}
        for r in own:
            resp = verifier.t1(goal_of(r), "", "  sorry", allow_sorry=True)[0]
            out[r["problem_id"]] = not (resp.errors or resp.failure or resp.timeout) and resp.has_sorry_warning
        return {"ok": bool(own) and all(out.values()), "problems": out}

    def decomposition():
        return decomposition_check(verifier, header)

    def index():
        t0 = time.monotonic()
        hits = retriever.search("Real.sqrt x < Real.sqrt y", 5, set())
        return {"ok": len(hits) == 5 and all(h["type"] for h in hits), "seconds": round(time.monotonic() - t0, 3),
                "hits": [h["name"] for h in hits], "documents": retriever.index.n_docs}

    for name, fn in zip(LEAN_CHECKS, (soundness, tampering, recovery, headers, decomposition, index)):
        suite.check(name, fn)
    bad = suite.missing(LEAN_CHECKS)
    suite.printer("REAL LEAN CHECKS: " + ("ALL PASSED" if not bad else f"NOT PASSED: {bad}"))
    return not bad


# ------------------------------------------------------------------ real model (GPU)
def _non_pilot_dev(lab: Lab, dataset: str, n: int) -> list[dict]:
    """Development problems outside the pilot, so that integration tests do not touch pilot or test problems."""
    pilot = set(lab.problems("pilot"))
    recs = [r for p, r in sorted(lab.problems("dev").items()) if p not in pilot and r["dataset"] == dataset]
    return recs[:: max(1, len(recs) // n)][:n]


def gpu_suite(lab: Lab, suite: Suite) -> bool:
    sampling = SamplingConfig(**lab.cfg["common"]["sampling"])
    be = lab.gen.backend
    slow = lab.hardware["profile"]["precision"] == "nf4"           # T4: same checks with shorter outputs
    easy, hard = _non_pilot_dev(lab, "minif2f", 16), _non_pilot_dev(lab, "putnambench", 6)

    def generation():
        r = easy[0]
        req = GenerationRequest("it", proof_prompt(goal_of(r)), 2048, 7, sampling)
        n_in = be.count_tokens(req.messages)
        t0 = time.monotonic()
        a = be.generate([req])[0]
        dt = max(time.monotonic() - t0, 1e-3)
        short = be.generate([GenerationRequest("it", req.messages, 64, 7, sampling)])[0]
        return {"ok": a.generated_tokens == len(a.output_token_ids) <= 2048 and a.input_tokens == n_in and len(a.text) > 50,
                "problem": r["problem_id"], "input_tokens": n_in, "output_tokens": a.generated_tokens, "finish": a.finish_reason,
                "single_stream_tokens_per_second": round(a.generated_tokens / dt, 1), "text_start": a.text[:300],
                "same_seed_prefix_identical": short.output_token_ids == a.output_token_ids[:len(short.output_token_ids)]}

    def batching():
        from concurrent.futures import ThreadPoolExecutor
        n = lab.hardware["profile"]["max_num_seqs"]
        reqs = [GenerationRequest(f"b{i}", proof_prompt(goal_of(easy[i % len(easy)])), 1024, 100 + i, sampling) for i in range(n)]
        t0 = time.monotonic()
        with ThreadPoolExecutor(n) as ex:
            res = list(ex.map(lambda q: be.generate([q])[0], reqs))
        dt, tok = max(time.monotonic() - t0, 1e-3), sum(x.generated_tokens for x in res)
        return {"ok": len(res) == n and all(x.generated_tokens > 0 for x in res), "concurrent_requests": n, "tokens": tok,
                "aggregate_tokens_per_second": round(tok / dt, 1), "gpu_memory_mib": backends.gpu_info()["memory_used_mib"]}

    def actions():
        """Forced RETRY, RETRY, REPAIR, RETRIEVE, REPLAN on hard development problems, in parallel."""
        from concurrent.futures import ThreadPoolExecutor

        cfg = lab.system_cfg("M1")
        if slow:
            cfg = {**cfg, "caps": {"RETRY": 2048, "REPAIR": 3072, "RETRIEVE": 2048, "SKETCH": 3072, "LEMMA": 2048}}

        def one(r):
            ep = Episode(goal_of(r), 11, 60000 if not slow else 20000, cfg, lab.gen, lab.verifier, lab.retriever)
            for a in ("RETRY", "RETRY", "REPAIR", "RETRIEVE", "REPLAN") if not slow else ("RETRY", "REPAIR", "RETRIEVE", "REPLAN"):
                if slow and a == "REPAIR" and not ep.s.solved and not ep.s.candidate.has_code:
                    parts, fb = lab.verifier.check_output(ep.s.goal, _wrap(ep.s.goal, "  norm_num [atp_unknown_name]"))
                    ep._new_candidate(parts, fb, "RETRY", 0)        # a short output without code: repair a given failed proof
                if ep.s.solved:
                    break
                if a == "REPAIR" and not ep.s.candidate.has_code:
                    continue
                ep.run(a)
            return r["problem_id"], [(h.action, h.calls, h.category_after, h.reason[:160], h.detail) for h in ep.s.history], \
                ep.s.budget.used, sum(h.tokens_out for h in ep.s.history)
        todo = hard[:3] + easy[:1] if slow else hard + easy[:4]
        with ThreadPoolExecutor(len(todo)) as ex:
            rows = list(ex.map(one, todo))
        lab.gen.store.flush()
        seen = {a: sum(h[0] == a and h[1] > 0 for r in rows for h in r[1]) for a in ("RETRY", "REPAIR", "RETRIEVE", "REPLAN")}
        sk = [h[4].get("sketch") for r in rows for h in r[1] if h[0] == "REPLAN"]
        ret = [h[4] for r in rows for h in r[1] if h[0] == "RETRIEVE"]
        proven = sum(len(h[4].get("proven", [])) for r in rows for h in r[1])
        ok = all(seen.values()) and all(len(x["retrieved"]) == 5 for x in ret) and all(r[2] == r[3] for r in rows)
        return {"ok": ok, "executed": seen, "sketches": sk, "valid_sketches": sk.count("valid"), "lemmas_proven": proven,
                "note": "valid_sketches = 0 would mean that the model did not produce a usable decomposition in this sample",
                "episodes": [{"problem": r[0], "history": [h[:4] for h in r[1]], "tokens": r[2]} for r in rows]}

    def budget():
        from concurrent.futures import ThreadPoolExecutor

        from ..agent.policies import POLICIES
        out = {}

        def one(s):
            cfg = lab.system_cfg(s)
            ep = Episode(goal_of(hard[1]), 12, 3000, cfg, lab.gen, lab.verifier, lab.retriever)
            run_episode(ep, POLICIES[cfg["policy"]](cfg, PRIOR), 64)
            out[s] = {"used": ep.s.budget.used, "actions": [h.action for h in ep.s.history],
                      "returned": sum(h.tokens_out for h in ep.s.history), "first_key": ep.s.history[0].detail["calls"][0]["key"]}
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(one, ("B1", "B2", "B3", "M1")))
        ok = all(v["used"] == v["returned"] <= 3000 for v in out.values()) and len({v["first_key"] for v in out.values()}) == 1
        return {"ok": ok, "systems": out}

    def resume():
        """Two systems on two problems; then results are ignored and replayed by a new Lab that only has the Drive cache."""
        recs = {r["problem_id"]: r for r in (hard[0], easy[1])}
        units = [Unit(p, s, 13, 3000 if slow else 6000) for p in recs for s in ("B2", "M1")]
        a = lab.run("integration", units, recs, PRIOR, 4, progress=suite.printer)
        keys = {s: lab.run_key(s, PRIOR) for s in ("B2", "M1")}
        first = {(r["problem_id"], r["system"]): r for r in latest(lab.results("integration"), keys)}
        lab2 = Lab(lab.ws, be, lab.verifier, lab.retriever, lab.hardware, lab.cfg)
        n0 = lab2.gen.new_tokens
        same = {}
        for u in units:
            r = lab2.episode(u, recs[u.problem_id], PRIOR)
            o = first[u.problem_id, u.system]
            same[f"{u.problem_id}/{u.system}"] = [h["action"] for h in r["history"]] == [h["action"] for h in o["history"]] \
                and r["tokens_out"] == o["tokens_out"] and r["solved"] == o["solved"]
        b = lab2.run("integration", units, recs, PRIOR, 4, progress=suite.printer)
        return {"ok": a["complete"] and all(same.values()) and lab2.gen.new_tokens == n0 and b["run_now"] == 0,
                "identical_replay": same, "tokens_generated_during_replay": lab2.gen.new_tokens - n0}

    for name, fn in zip(GPU_CHECKS, (generation, batching, actions, budget, resume)):
        suite.check(name, fn)
    bad = suite.missing(GPU_CHECKS)
    suite.printer("REAL GPU CHECKS: " + ("ALL PASSED" if not bad else f"NOT PASSED: {bad}"))
    return not bad


def require_integration(root: Path) -> None:
    bad = Suite(root).missing(LEAN_CHECKS + GPU_CHECKS)
    if bad:
        raise pl.StepError(f"Integration checks not passed with this package: {bad}. Run notebook 02 first.")


__all__ = ["REF_NAME", "Suite", "gpu_suite", "lean_suite", "require_integration", "setup_gpu", "setup_lean"]
