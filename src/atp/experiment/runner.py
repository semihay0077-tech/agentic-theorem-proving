"""Experiment runner: independent episodes in parallel threads, strictly sequential actions within each episode."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .. import pipeline as pl
from .. import stage2_final
from ..agent.actions import Episode, Retriever
from ..agent.policies import POLICIES, run_episode
from ..agent.prompts import proof_prompt
from ..agent.search import FastBM25
from ..config import REPO_ROOT, canonical_json, config_hash, deep_merge, load_yaml
from ..integrity import atomic_write_json, read_json, sha256_file
from ..lean.pool import HeaderRepl, ReplPool
from ..lean.verify import Goal, Verifier
from ..provenance import fingerprint
from ..retrieval.bm25 import BM25Index
from .calibrate import PRIOR, calibrate
from .store import CachedGenerator, PartStore

AGENT_CODE = ("agent/actions.py", "agent/decompose.py", "agent/features.py", "agent/policies.py", "agent/prompts.py",
              "agent/search.py", "agent/state.py", "lean/verify.py", "lean/pool.py", "lean/messages.py")


class NotApproved(RuntimeError):
    """Test-set modes need an approved, frozen experiment configuration."""


def load_agent_config() -> dict:
    return load_yaml(REPO_ROOT / "configs" / "agent.yaml")


def load_experiment(mode: str) -> dict:
    return load_yaml(REPO_ROOT / "configs" / "experiments" / f"{mode}.yaml")


def goal_of(rec: dict) -> Goal:
    return Goal(rec["name"], rec["header"], rec["formal_statement"])


def ram_gb(field: str = "MemAvailable") -> float:
    try:
        with open("/proc/meminfo") as fh:
            return next(int(x.split()[1]) / 2**20 for x in fh if x.startswith(field))
    except (OSError, StopIteration):
        return 4.0


def lean_workers() -> int:
    """About 5 GB per worker is reserved (estimate); one CPU is left for the engine."""
    return max(1, min((os.cpu_count() or 2) - 1, int((ram_gb() - 6) // 5), 8))


def open_verifier(ws, env_key: str = "E1", workers: int | None = None, cfg: dict | None = None) -> Verifier:
    c, l = (cfg or load_agent_config())["verifier"], ws.cfg["lean"]
    pl._verify_checkout(ws, env_key)
    mdir = ws.mathlib_dir(env_key)
    pool = ReplPool(lambda: HeaderRepl(mdir, recycle_after=c["recycle_after"], startup_timeout=l["repl_startup_timeout_s"],
                                       import_timeout=l["repl_import_timeout_s"]), workers or lean_workers())
    pool.warm_up()
    return Verifier(pool, mdir, c["t1_timeout_s"], c["t2_timeout_s"], c["t2_parallel"])


def open_retriever(ws, env_key: str = "E1") -> Retriever:
    """Loads the Stage 2 BM25 artifact (nothing is rebuilt)."""
    import gzip
    name = pl.index_name(ws, env_key, pl.load_problems(ws))
    if ws.artifacts.status(name, deep=True).value != "COMPLETE":
        raise pl.StepError(f"BM25 artifact {name} is not COMPLETE.")
    d = ws.artifacts.path(name)
    decls = {}
    with gzip.open(d / "corpus.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            decls[r["name"]] = {"kind": r["kind"], "type": r["type"]}
    return Retriever(FastBM25(BM25Index.load(d / "bm25_index.json.gz")), decls)


@dataclass(frozen=True)
class Unit:
    problem_id: str
    system: str
    seed: int
    budget: int


class Lab:
    """Everything needed to run episodes: backend, verifier, retriever, stores and configuration."""

    def __init__(self, ws, backend, verifier, retriever, hardware: dict | None = None, agent_cfg: dict | None = None,
                 root: Path | None = None, flush_seconds: float = 60.0):
        self.ws, self.verifier, self.retriever = ws, verifier, retriever
        self.cfg = self.base_cfg = agent_cfg or load_agent_config()
        self.root = Path(root) if root else ws.cfg.drive_root / "experiments"
        self.gen = CachedGenerator(backend, self.root / "call_cache", flush_seconds)
        self.hardware = hardware or {}
        self.flush_seconds = flush_seconds
        self._splits: str | None = None
        code = {f: sha256_file(Path(pl.__file__).parent / f) for f in AGENT_CODE}
        self.code_fp = fingerprint(code)

    # -------------------------------------------------------------- configuration
    def system_cfg(self, system: str) -> dict:
        s = self.cfg["systems"][system]
        return {**deep_merge(self.cfg["common"], s.get("set", {})), "policy": s["policy"]}

    def run_key(self, system: str, calibration: dict) -> str:
        """Identity of results: code, system configuration, calibration, model backend, precision and GPU type."""
        cal = calibration if self.system_cfg(system)["policy"] in ("M1", "B3") else None
        return fingerprint({"code": self.code_fp, "cfg": self.system_cfg(system), "verifier": self.cfg["verifier"],
                            "cal": cal, "backend": self.gen.desc, "gpu": gpu_class(self),
                            "splits": self.split_fingerprint()})[:12]

    def split_fingerprint(self) -> str:
        if self._splits is None:
            p = self.ws.artifacts.path("splits_frozen") / "split_manifest.json"
            self._splits = read_json(p)["fingerprint"] if p.exists() else "none"
        return self._splits

    def problems(self, part: str) -> dict[str, dict]:
        return {r["problem_id"]: r for r in stage2_final.load_split(self.ws, part)}

    # -------------------------------------------------------------- one episode
    def episode(self, unit: Unit, rec: dict, calibration: dict, should_stop=None) -> dict:
        cfg = self.system_cfg(unit.system)
        ep = Episode(goal_of(rec), unit.seed, unit.budget, cfg, self.gen, self.verifier, self.retriever)
        t0 = time.monotonic()
        res = run_episode(ep, POLICIES[cfg["policy"]](cfg, calibration), cfg["max_actions"], should_stop)
        h = [asdict(r) for r in ep.s.history]
        if ep.s.budget.used != sum(r["tokens_out"] for r in h) or ep.s.budget.used > unit.budget:
            raise AssertionError("token accounting mismatch")
        infra = sum(c.feedback.infra for c in ep.s.failed)
        return {**asdict(unit), **res, "dataset": rec["dataset"], "category": rec["category"],
                "run_key": self.run_key(unit.system, calibration), "header_origin": rec.get("header_origin"),
                "wall_seconds": round(time.monotonic() - t0, 2), "history": h, "final_code": ep.s.final_code,
                "initial_solved": h[0]["success"], "verifier_infra_failures": infra,
                "model_seconds": round(sum(r["model_seconds"] for r in h), 2),
                "lean_seconds": round(sum(r["lean_seconds"] for r in h), 2),
                "retrieval_seconds": round(sum(r["retrieval_seconds"] for r in h), 3),
                "cached_calls": sum(r["cached_calls"] for r in h), "status": "OK",
                "utc": _dt.datetime.utcnow().isoformat() + "Z"}

    # -------------------------------------------------------------- many episodes
    def results(self, mode: str) -> list[dict]:
        return PartStore(self.root / mode / "episodes").read()

    def run(self, mode: str, units: list[Unit], records: dict, calibration: dict, concurrency: int,
            max_hours: float | None = None, progress=print) -> dict:
        """Run the units that have no valid result yet. Safe to interrupt and to call again."""
        store = PartStore(self.root / mode / "episodes", self.flush_seconds)
        keys = {s: self.run_key(s, calibration) for s in {u.system for u in units}}
        done = {(r["problem_id"], r["system"], r["seed"], r["budget"]) for r in store.read()
                if r["status"] == "OK" and r["run_key"] == keys.get(r["system"])}
        todo = [u for u in units if (u.problem_id, u.system, u.seed, u.budget) not in done]
        progress(f"[{mode}] {len(units)} episodes, {len(units) - len(todo)} already done, {len(todo)} to run "
                 f"({concurrency} at a time)")
        stop, t0, n0 = threading.Event(), time.monotonic(), self.gen.new_tokens
        stats: Counter = Counter()
        lock = threading.Lock()

        def flusher():
            while not stop.wait(self.flush_seconds):
                for st in (store, self.gen.store):
                    try:
                        st.flush()
                    except OSError as exc:
                        progress(f"Drive write failed, will retry: {exc}")

        def work(u: Unit):
            if stop.is_set():
                return
            if max_hours and time.monotonic() - t0 > max_hours * 3600:
                stop.set()
                return
            for attempt in (1, 2):
                try:
                    r = self.episode(u, records[u.problem_id], calibration, stop.is_set)
                    break
                except InterruptedError:
                    return
                except Exception as exc:  # noqa: BLE001 - recorded as an infrastructure failure, never as "unsolved"
                    r = {**asdict(u), "run_key": keys[u.system], "status": "FAILED_INFRA", "attempt": attempt,
                         "error": f"{type(exc).__name__}: {exc}"[:2000], "trace": traceback.format_exc()[-3000:]}
                    if not self.gen.backend.healthy():
                        stop.set()
                        break
            store.add(r)
            with lock:
                stats[r["status"]] += 1
                stats["solved"] += bool(r.get("solved"))
                n = stats["OK"] + stats["FAILED_INFRA"]
            if n % max(1, min(20, len(todo) // 10 or 1)) == 0 or n == len(todo):
                dt = time.monotonic() - t0
                new = self.gen.new_tokens - n0
                progress(f"[{mode}] {n}/{len(todo)} episodes, {stats['solved']} solved, {stats['FAILED_INFRA']} infra "
                         f"failures, {new:,} new tokens, {new / max(dt, 1):.0f} tok/s, {dt / 60:.1f} min")

        fl = threading.Thread(target=flusher, daemon=True)
        fl.start()
        try:
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                futs = [ex.submit(work, u) for u in todo]
                try:
                    for f in futs:
                        f.result()
                except KeyboardInterrupt:
                    stop.set()
                    for f in futs:
                        f.cancel()
                    progress("Interrupted: finishing the calls in progress and saving. Run the cell again to continue.")
                    raise
        finally:
            stop.set()
            store.flush()
            self.gen.store.flush()
        dt, new = time.monotonic() - t0, self.gen.new_tokens - n0
        rep = {"mode": mode, "requested": len(units), "run_now": stats["OK"] + stats["FAILED_INFRA"], "failed_infra": stats["FAILED_INFRA"],
               "wall_seconds": round(dt, 1), "new_tokens": new, "new_tokens_per_second": round(new / max(dt, 1e-9), 1),
               "complete": stats["OK"] + stats["FAILED_INFRA"] == len(todo) and stats["FAILED_INFRA"] <= 0.05 * len(units),
               "concurrency": concurrency, "utc": _dt.datetime.utcnow().isoformat() + "Z",
               "hardware": self.hardware, "backend": self.gen.desc}
        PartStoreLog(self.root / mode / "sessions.jsonl").append(rep)
        return rep


class PartStoreLog:
    """Small append-only session log."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def append(self, rec: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out


def units_for(records: dict, systems: list[str], seeds: list[int], budget: int) -> list[Unit]:
    """Interleaved by problem, then seed, then system, so that partial completion stays balanced."""
    return [Unit(p, s, sd, budget) for sd in seeds for p in records for s in systems]


# ------------------------------------------------------------------ pilot
def gpu_class(lab: Lab) -> str | None:
    """A100 40 GB and 80 GB run the same precision and software; every other GPU counts under its own name."""
    name = lab.hardware.get("name")
    return "A100" if name and "A100" in name else name


def gpu_context(lab: Lab) -> dict:
    """What measurements and GPU checks are valid for."""
    return {"gpu": lab.hardware.get("name"), "backend": lab.gen.desc}


def plan_path(lab: Lab) -> Path:
    return lab.root / "benchmark" / "plan.json"


def read_plan(lab: Lab) -> dict | None:
    """The stored benchmark result, if it was measured with this GPU type and backend."""
    p = plan_path(lab)
    plan = read_json(p) if p.exists() else None
    return plan if plan and canonical_json(plan["context"]) == canonical_json(gpu_context(lab)) else None


def apply_agent(lab: Lab, exp: dict) -> None:
    """Settings of an experiment that apply to ALL systems (token limits per call)."""
    lab.cfg = deep_merge(lab.base_cfg, {"common": exp["agent_common"]}) if exp.get("agent_common") else lab.base_cfg


def pilot_experiment(lab: Lab) -> dict:
    """The full pilot on A100/L4; on a T4 the size chosen by the benchmark."""
    plan = read_plan(lab)
    if plan is None:
        if lab.hardware.get("profile", {}).get("precision") == "nf4":
            raise pl.StepError("Run the throughput benchmark first: from atp.experiment import benchmark; benchmark.run(lab)")
        return load_experiment("pilot")
    exp = load_experiment(plan["pilot"]["name"])
    return {**exp, **({"problems": plan["pilot"]["problems"]} if plan["pilot"].get("problems") else {})}


def first_by_hash(recs: dict, wanted: dict) -> dict:
    out = {}
    for ds, n in wanted.items():
        ids = sorted((p for p, r in recs.items() if r["dataset"] == ds), key=lambda p: hashlib.sha256(p.encode()).hexdigest())
        out.update({p: recs[p] for p in ids[:n]})
    return out


def collect_pools(lab: Lab, records: dict, seed: int, k: int, concurrency: int, mode: str, progress=print) -> list[list[dict]]:
    """k independent whole-proof attempts per development problem, without stopping at a success.

    They are the attempts that B1 would make with a large enough budget, so later systems reuse them from the cache."""
    from ..agent.actions import call_seed
    from ..model.interfaces import GenerationRequest, SamplingConfig
    cfg = lab.system_cfg("B1")
    store = PartStore(lab.root / mode / "pools", lab.flush_seconds)
    tag = fingerprint({"code": lab.code_fp, "cfg": cfg, "backend": lab.gen.desc, "splits": lab.split_fingerprint()})[:12]
    have = {(r["problem"], r["i"]): r for r in store.read() if r["tag"] == tag and r["seed"] == seed}

    def one(job):
        pid, i = job
        if (pid, i) in have:
            return have[pid, i]
        g = goal_of(records[pid])
        msgs = proof_prompt(g)
        s = SamplingConfig(**cfg["sampling"])
        ph = GenerationRequest("", msgs, 1, 0, s).prompt_hash()
        res = lab.gen.generate([GenerationRequest(f"{g.name}:{seed}:POOL:{i}", msgs, cfg["caps"]["RETRY"],
                                                  call_seed(g.name, seed, "RETRY", i, ph), s)])[0]
        parts, fb = lab.verifier.check_output(g, res.text, True)
        r = {"tag": tag, "problem": pid, "seed": seed, "i": i, "tokens": res.generated_tokens, "tokens_in": res.input_tokens,
             "finish": res.finish_reason, "ok": fb.ok, "category": fb.category, "reason": fb.reason,
             "code": f":= by\n{parts.body}" if parts else None, "errors": [e["data"] for e in fb.errors],
             "rewritten": fb.statement_rewritten, "t1": fb.t1_seconds, "t2": fb.t2_seconds, "model_seconds": res.gpu_seconds,
             "cached": bool(res.meta.get("cached")), "infra": fb.infra}
        store.add(r)
        return r

    jobs = [(p, i) for i in range(k) for p in records]
    t0, n0, out = time.monotonic(), lab.gen.new_tokens, []
    progress(f"[{mode}] attempt pools: {len(jobs)} attempts, {sum(j in have for j in jobs)} already done")
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        try:
            for n, r in enumerate(ex.map(one, jobs), 1):
                out.append(r)
                if n % 40 == 0 or n == len(jobs):
                    dt, new = time.monotonic() - t0, lab.gen.new_tokens - n0
                    progress(f"[{mode}] pools {n}/{len(jobs)}: {sum(x['ok'] for x in out)} proofs, {new:,} new tokens, "
                             f"{new / max(dt, 1):.0f} tok/s")
        finally:
            store.flush()
            lab.gen.store.flush()
    dt, new = time.monotonic() - t0, lab.gen.new_tokens - n0
    if new:
        PartStoreLog(lab.root / mode / "sessions.jsonl").append(
            {"mode": "pools", "wall_seconds": round(dt, 1), "new_tokens": new, "new_tokens_per_second": round(new / max(dt, 1e-9), 1),
             "hardware": lab.hardware, "backend": lab.gen.desc, "concurrency": concurrency})
    return [[r for r in out if r["problem"] == p] for p in records]


def run_pilot(lab: Lab, concurrency: int, exp: dict | None = None, progress=print) -> dict:
    """Development problems only. Order: attempt pools, B1/B2/EXPLORE, calibration, B3/M1, final calibration."""
    exp = exp or pilot_experiment(lab)
    apply_agent(lab, exp)
    recs = lab.problems("pilot")
    if set(recs) & set(lab.problems("test")):
        raise AssertionError("pilot and test overlap")
    n = exp.get("max_problems")
    if n:
        keep = sorted(recs, key=lambda p: hashlib.sha256(p.encode()).hexdigest())[:n]
        recs = {p: r for p, r in recs.items() if p in keep}
    if exp.get("problems"):
        recs = first_by_hash(recs, exp["problems"])
    B, seeds = exp["budget"], exp["seeds"]
    reps = [lab.run("pilot", units_for(recs, ["B1", "B2", "EXPLORE"], seeds, B), recs, PRIOR, concurrency, progress=progress)] \
        if exp.get("skip_pools") else []
    pools = [] if exp.get("skip_pools") else collect_pools(lab, recs, seeds[0], exp["pool_attempts"], concurrency, "pilot", progress)
    if not reps:
        reps.append(lab.run("pilot", units_for(recs, ["B1", "B2", "EXPLORE"], seeds, B), recs, PRIOR, concurrency, progress=progress))
    cal_path = lab.root / "pilot" / "calibration_stage1.json"
    cal_id = {"B": B, "keys": [lab.run_key(s, PRIOR) for s in ("B1", "B2", "EXPLORE")], "n": len(recs)}
    if cal_path.exists() and read_json(cal_path).get("id") == cal_id:
        cal = read_json(cal_path)["calibration"]              # fixed once, so that a resumed pilot keeps its results
    else:
        if not reps[0]["complete"]:
            raise RuntimeError("The first pilot block is not complete (see the messages above). Run the cell again.")
        rows = latest(lab.results("pilot"), {s: lab.run_key(s, PRIOR) for s in ("B1", "B2", "EXPLORE")}, B, set(recs))
        cal = calibrate(rows, pools, B, lab.cfg["common"]["hot_start"], lab.cfg["common"]["max_breakdowns"])
        atomic_write_json(cal_path, {"id": cal_id, "calibration": cal})
    progress(f"[pilot] calibration: B3 lambda {cal['b3_lambda']:g}; M1 success rates "
             f"{ {k: round(v, 3) for k, v in cal['p_marginal'].items()} }")
    reps.append(lab.run("pilot", units_for(recs, ["B3", "M1"], seeds, B), recs, cal, concurrency, progress=progress))
    return {"calibration": cal, "experiment": exp, "runs": reps, "complete": all(r["complete"] for r in reps)}


def latest(rows: list[dict], keys: dict[str, str], budget: int | None = None, problems: set | None = None) -> list[dict]:
    """One OK record per unit for the given run keys."""
    out = {}
    for r in rows:
        if r["status"] == "OK" and keys.get(r["system"]) == r["run_key"] and (budget is None or r["budget"] == budget) \
                and (problems is None or r["problem_id"] in problems):
            out.setdefault((r["problem_id"], r["system"], r["seed"], r["budget"]), r)
    return list(out.values())


# ------------------------------------------------------------------ test-set modes (locked until approval)
def select_test(lab: Lab, exp: dict) -> dict:
    """The complete test set, or a deterministic subset with both benchmarks (independent of any result)."""
    recs = lab.problems("test")
    out = {}
    for ds, n in exp["test_problems"].items():
        ids = [p for p, r in recs.items() if r["dataset"] == ds]
        ids.sort(key=lambda p: hashlib.sha256(f"DSAI582-ATP-2026-subset:{p}".encode()).hexdigest())
        out.update({p: recs[p] for p in ids[:n]})
    return out


def approval_path(lab: Lab) -> Path:
    return lab.ws.review_dir / "main_experiment_approval.json"


def final_scope(scope: str) -> dict:
    """`preferred`, `deadline_safe` or `t4`: {"main": ..., "ablation": ...}."""
    if scope == "preferred":
        return {"main": load_experiment("main"), "ablation": load_experiment("ablation")}
    if scope in ("deadline_safe", "t4", "intermediate"):
        return load_experiment(scope)
    raise ValueError(f"unknown scope {scope!r}")


def approval_binding(lab: Lab, scope: str, calibration: dict) -> dict:
    return {"scope": scope, "experiment_hash": config_hash(final_scope(scope)), "calibration_hash": config_hash(calibration), "code": lab.code_fp[:16],
            "backend": lab.gen.desc, "gpu": gpu_class(lab), "splits": lab.split_fingerprint()}


def record_approval(lab: Lab, scope: str, statement: str) -> dict:
    """Freeze the approved scope and the pilot calibration. Call it only after the joint decision on the pilot."""
    if statement.strip() != f"I approve the {scope} scope after evaluating the pilot":
        raise NotApproved(f'Type exactly: "I approve the {scope} scope after evaluating the pilot"')
    cal_file = lab.root / "calibration_frozen.json"
    if not (lab.root / "pilot" / "pilot_report.json").exists() or not cal_file.exists():
        raise NotApproved("The pilot report and the frozen calibration are missing; finish the pilot first.")
    if scope in ("t4", "intermediate") and read_json(cal_file).get("budget") != final_scope(scope)["main"]["budget"]:
        raise NotApproved("The calibration was made with another token budget than this scope uses.")
    doc = {**approval_binding(lab, scope, read_json(cal_file)), "statement": statement,
           "utc": _dt.datetime.utcnow().isoformat() + "Z"}
    if approval_path(lab).exists() and (lab.root / "main" / "episodes").exists() and lab.results("main"):
        raise NotApproved("Test results already exist; the approved scope cannot be changed any more.")
    atomic_write_json(approval_path(lab), doc)
    return doc


def check_approval(lab: Lab, calibration: dict) -> dict:
    """Returns the approved scope; refuses if anything relevant changed since the approval."""
    p = approval_path(lab)
    if not p.exists():
        raise NotApproved("Test-set runs are locked. They start only after the pilot was evaluated and the final "
                          f"configuration was approved and saved as {p.name}.")
    got = read_json(p)
    want = approval_binding(lab, got["scope"], calibration)
    bad = [k for k, v in want.items() if canonical_json(got.get(k)) != canonical_json(v)]
    if bad:
        raise NotApproved(f"The approval on file was given for a different setup (differs in: {bad}).")
    return final_scope(got["scope"])


def run_test_mode(lab: Lab, mode: str, concurrency: int, max_hours: float | None = None, progress=print,
                  systems: list[str] | None = None, seeds: list[int] | None = None) -> dict:
    """`main` or `ablation`. Refuses to run without a matching approval file. `systems` selects a part of the approved ones;
    `seeds` may only name the pre-specified extension seeds."""
    if mode not in ("main", "ablation"):
        raise ValueError(mode)
    cal_file = lab.root / "calibration_frozen.json"
    if not cal_file.exists():
        raise NotApproved("No frozen calibration. The pilot must be completed and evaluated first.")
    cal = read_json(cal_file)
    scope = check_approval(lab, cal)
    apply_agent(lab, scope)
    recs, exp = select_test(lab, scope["main"]), scope[mode]
    if not set(systems or []) <= set(exp["systems"]) or not set(seeds or []) <= set(scope.get("extension_seeds", [])):
        raise NotApproved("Only the approved systems and the pre-specified extension seeds can be run.")
    return lab.run(mode, units_for(recs, systems or exp["systems"], seeds or exp["seeds"], exp["budget"]), recs, cal, concurrency,
                   max_hours, progress)
