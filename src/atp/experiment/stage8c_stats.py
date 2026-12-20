"""Stage 8C analysis: original 143, new problems, combined, per benchmark, per seed. Same statistics as Stage 8B.

A set of theorems is analysed only with the seeds for which BOTH compared systems finished EVERY theorem of the set; a set that
does not have all three seeds is labelled incomplete. Partial blocks are never mixed into a set."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import statistics as st
from collections import Counter

import numpy as np

from ..integrity import atomic_write_json, atomic_write_text
from . import analysis as A
from . import multiseed as M
from . import runner as R
from . import stage8c_data as D

SEEDS, BUDGET = [101, 202, 303], 32768
MAIN = ["B1", "B2", "B3", "M1"]
ABL = ["M1_no_cost", "M1_no_repair", "M1_no_retrieve", "M1_no_error_features"]
PAIRS = [("M1", "B3", "primary"), ("M1", "B1", "secondary"), ("M1", "B2", "secondary")] + [(s, "M1", "ablation") for s in ABL]
PLAN = {
    "status": "Stage 8C is an extension of the protocol, written after the Stage 8B results were known. The newly added problems are "
              "a prospective evaluation of the frozen methods; the combined analysis includes data that had already been observed and "
              "is not a preregistered confirmatory study.",
    "primary": "M1 - B3 solve rate at 32,768 generated tokens on the NEW problems, averaged over seeds 101, 202 and 303 within each "
               "theorem; exact sign-flip test on theorem sums; theorem-clustered bootstrap stratified by benchmark (10,000).",
    "also_reported": "the same for the original 143 and for the combined set; per benchmark; per seed (with exact McNemar); micro "
                     "(each theorem equal) and macro (each benchmark equal) averages; tokens per problem and per solved theorem.",
    "secondary": "M1 - B1, M1 - B2 (Holm); ablations - M1 (Holm); after a failed first attempt; seeds 202 and 303 only.",
    "descriptive": "action use and success conditional on selection (not causal); REPLAN assemblies vs. sketches that already were "
                   "complete proofs; B3 breakdown choices; between-seed variation; success-cost curves.",
    "intervals": "conditional on the evaluated seeds; describe uncertainty over theorems only.",
    "stopping": "only GPU availability, technical failure or the deadline; never a p value.",
}


def load_new(lab8: R.Lab, man: dict, cal: dict) -> dict:
    ids = {r["problem_id"] for r in man["problems"]}
    rows: dict = {s: {} for s in MAIN + ABL}
    for mode, syss in (("main", MAIN), ("ablation", ABL)):
        keys = {s: lab8.run_key(s, cal) for s in syss}
        for r in R.latest(lab8.results(mode), keys, BUDGET, ids):
            rows[r["system"]].setdefault(r["seed"], {})[r["problem_id"]] = r
    return rows


def seeds_for(rows: dict, a: str, b: str, ids: list[str]) -> list[int]:
    return [sd for sd in SEEDS if all(p in rows[a].get(sd, {}) and p in rows[b].get(sd, {}) for p in ids)]


def macro(rows: dict, a: str, b: str, seeds: list[int], ids: list[str], strata: dict) -> dict:
    groups = sorted({strata[p] for p in ids})
    W = M.weights([strata[p] for p in ids])
    d = np.array([sum(rows[a][s][p]["solved"] - rows[b][s][p]["solved"] for s in seeds) / len(seeds) for p in ids])
    g = np.array([strata[p] for p in ids])
    per = {k: float(d[g == k].mean()) for k in groups}
    boot = np.mean([W[:, g == k] @ d[g == k] / (g == k).sum() for k in groups], axis=0)
    return {"benchmarks": groups, "difference": round(float(np.mean(list(per.values()))), 5), "ci95": M.ci(boot),
            "per_benchmark": {k: round(v, 5) for k, v in per.items()}}


def rate(rows: dict, s: str, seeds: list[int], ids: list[str], strata: dict) -> dict:
    per_seed = [sum(rows[s][sd][p]["solved"] for p in ids) / len(ids) for sd in seeds]
    groups = sorted({strata[p] for p in ids})
    mac = st.fmean(st.fmean(rows[s][sd][p]["solved"] for sd in seeds for p in ids if strata[p] == k) for k in groups)
    tok = sum(rows[s][sd][p]["tokens_out"] for sd in seeds for p in ids)
    k = sum(rows[s][sd][p]["solved"] for sd in seeds for p in ids)
    return {"seeds": seeds, "solved_per_seed": [round(x * len(ids)) for x in per_seed], "micro_solve_rate": round(st.fmean(per_seed), 5),
            "macro_solve_rate": round(mac, 5), "sd_between_seeds": round(st.stdev(per_seed), 5) if len(seeds) > 1 else None,
            "mean_tokens": round(tok / (len(ids) * len(seeds)), 1), "tokens_per_solved": round(tok / k, 1) if k else None}


def analyse_set(rows: dict, ids: list[str], strata: dict) -> dict:
    out: dict = {"theorems": len(ids), "composition": dict(Counter(strata[p] for p in ids)), "systems": {}, "comparisons": {}}
    for s in MAIN + ABL:
        sd = seeds_for(rows, s, s, ids)
        if sd:
            out["systems"][s] = {**rate(rows, s, sd, ids, strata), "complete": len(sd) == len(SEEDS)}
    for a, b, kind in PAIRS:
        sd = seeds_for(rows, a, b, ids)
        if not sd:
            continue
        c = M.compare(rows[a], rows[b], sd, ids, strata)
        c["macro"] = macro(rows, a, b, sd, ids, strata)
        c["complete"] = len(sd) == len(SEEDS)
        if kind == "primary" and 101 in sd and len(sd) > 1:
            c["seeds_202_303_only"] = {k: v for k, v in M.compare(rows[a], rows[b], [x for x in sd if x != 101], ids, strata).items()
                                       if k in ("seeds", "solve_rate_difference", "solve_rate_difference_ci95", "sign_flip_exact_p",
                                                "tokens_per_solved_ratio", "tokens_per_solved_ratio_ci95")}
        out["comparisons"][f"{a} - {b}"] = {"kind": kind, **c}
    for kind in ("secondary", "ablation"):
        for k, v in M.holm({k: c["sign_flip_exact_p"] for k, c in out["comparisons"].items() if c["kind"] == kind}).items():
            out["comparisons"][k]["sign_flip_p_holm"] = v
    main = [s for s in MAIN if s in out["systems"]]
    if main:
        sds = {s: out["systems"][s]["seeds"] for s in main}
        out["curves"] = {s: {str(b): round(sum(A.solved_at(rows[s][sd][p], b) for sd in sds[s] for p in ids) / (len(ids) * len(sds[s])), 5)
                             for b in A.GRID} for s in main}
    return out


def unit_status(rows: dict, man: dict) -> list[dict]:
    from .stage8c import SCHEDULE
    out = []
    for k, (mode, systems, ds, seed) in enumerate(SCHEDULE):
        ids = [r["problem_id"] for r in man["problems"] if ds in (None, r["dataset"])]
        done = {s: sum(p in rows[s].get(seed, {}) for p in ids) for s in systems}
        out.append({"block": k + 1, "mode": mode, "benchmark": ds or "all new", "seed": seed, "systems": systems,
                    "finished": done, "planned": len(ids) * len(systems), "complete": all(v == len(ids) for v in done.values())})
    return out


def analyse(ws, lab: R.Lab, lab8: R.Lab, printer=None) -> dict:
    man, orig_man = D.load_manifest(ws), D.load_manifest(ws, "original_143")
    old, _, _ = M.load(lab, "intermediate")
    new = load_new(lab8, man, json.loads((lab.root / "calibration_frozen.json").read_text(encoding="utf-8")))
    rows = {s: {sd: {**old.get(s, {}).get(sd, {}), **new.get(s, {}).get(sd, {})} for sd in SEEDS} for s in MAIN + ABL}
    strata = {r["problem_id"]: r["dataset"] for r in orig_man["problems"] + man["problems"]}
    orig, newi = [r["problem_id"] for r in orig_man["problems"]], [r["problem_id"] for r in man["problems"]]
    units = unit_status(new, man)
    sets = {"original_143": orig, "new_problems": newi, "combined": orig + newi}
    for ds in sorted({strata[p] for p in orig + newi}):
        sets[f"benchmark:{ds}"] = [p for p in orig + newi if strata[p] == ds]
        if any(strata[p] == ds for p in newi):
            sets[f"new_only:{ds}"] = [p for p in newi if strata[p] == ds]
    res = {k: analyse_set(rows, v, strata) for k, v in sets.items() if v}
    full = {s: [sd for sd in SEEDS if all(p in rows[s][sd] for p in orig + newi)] for s in MAIN + ABL}
    rep, ret = M.replan_and_retrieval(rows, {s: [sd for sd in SEEDS if all(p in rows[s][sd] for p in orig)] for s in rows}, 8192)
    b3 = {}
    for sd in SEEDS:
        dec = [h["detail"]["router"] for r in rows["B3"][sd].values() for h in r["history"] if "q" in h["detail"].get("router", {})]
        b3[str(sd)] = {"episodes": len(rows["B3"][sd]), "routed_decisions": len(dec), "breakdown_chosen": sum(d["q"] < d["lambda"] * d["c"] for d in dec)}
    E = [r for s in rows for sd in SEEDS for r in rows[s][sd].values()]
    out = {"utc": _dt.datetime.utcnow().isoformat() + "Z", "plan": PLAN, "budget": BUDGET, "sets": res,
           "completeness": {"units": units, "summary": f"{sum(u['complete'] for u in units)}/{len(units)} Stage 8C blocks complete",
                            "systems_complete_on_combined": {s: v for s, v in full.items()}},
           "actions_new": M.action_table(new, {s: [sd for sd in SEEDS if new[s].get(sd)] for s in new}),
           "replan_original_complete_seeds": rep, "retrieval_original_complete_seeds": ret, "b3_breakdown_choices": b3,
           "checks": {"episodes": len(E), "over_budget": sum(r["tokens_out"] > BUDGET for r in E),
                      "episode_tokens_differ_from_sum_of_calls": sum(r["tokens_out"] != sum(c["out"] for c in M._calls(r)) for r in E),
                      "verifier_infra_failures": sum(r["verifier_infra_failures"] for r in E),
                      "duplicate_units": len(E) - len({(r["system"], r["seed"], r["problem_id"]) for r in E}),
                      "new_calls_shared_between_seeds": shared(new)}}
    out["replan_and_retrieval_new"] = dict(zip(("replan", "retrieval"), M.replan_and_retrieval(
        new, {s: [sd for sd in SEEDS if new[s].get(sd)] for s in new}, 8192)))
    out["markdown"] = markdown(out)
    d = D.root(ws) / "analysis"
    atomic_write_json(d / "stage8c_analysis.json", {k: v for k, v in out.items() if k != "markdown"})
    atomic_write_text(d / "stage8c_analysis.md", out["markdown"])
    atomic_write_json(d / "completeness.json", out["completeness"])
    tables(d / "tables", out, new)
    try:
        for name in ("new_problems", "combined"):
            x = res.get(name)
            if x and x.get("comparisons"):
                M.figures({"curves": {"mean_solve_rate": x.get("curves", {}), "seeds": {s: x["systems"][s]["seeds"] for s in x.get("curves", {})}},
                           "comparisons": {k: {"kind": v["kind"], "all": v} for k, v in x["comparisons"].items()}}, d / "figures" / name)
    except ImportError as exc:
        out["figures"] = str(exc)
    return out


def shared(new: dict) -> dict:
    keys = {sd: {c["key"] for s in new for r in new[s].get(sd, {}).values() for c in M._calls(r)} for sd in SEEDS}
    return {f"{a}/{b}": len(keys[a] & keys[b]) for i, a in enumerate(SEEDS) for b in SEEDS[i + 1:]}


def tables(d, out: dict, new: dict) -> None:
    rows = []
    for name, x in out["sets"].items():
        for s, v in x["systems"].items():
            rows.append({"set": name, "system": s, **{k: (json.dumps(w) if isinstance(w, list) else w) for k, w in v.items()}})
    if rows:
        M._csv(d / "systems.csv", rows)
    comp = [{"set": name, "comparison": k, "kind": c["kind"], "complete": c["complete"], "seeds": " ".join(map(str, c["seeds"])),
             **{f: c.get(f) for f in ("solve_rate_difference", "solve_rate_difference_ci95", "sign_flip_exact_p", "sign_flip_p_holm",
                                       "mean_token_difference", "mean_token_difference_ci95", "tokens_per_solved_ratio", "tokens_per_solved_ratio_ci95")},
             "macro_difference": c["macro"]["difference"], "macro_ci95": c["macro"]["ci95"],
             **{f"seed_{s}_difference": v["solve_rate_difference"] for s, v in c["per_seed"].items()},
             **{f"seed_{s}_mcnemar_p": v["mcnemar_exact_p"] for s, v in c["per_seed"].items()}}
            for name, x in out["sets"].items() for k, c in x["comparisons"].items()]
    if comp:
        M._csv(d / "comparisons.csv", comp)
    E = [r for s in new for sd in new[s] for r in new[s][sd].values()]
    if E:
        M._csv(d / "new_episodes.csv", [{f: r[f] for f in ("system", "seed", "problem_id", "dataset", "solved", "initial_solved", "stop",
                                                           "tokens_out", "tokens_in", "n_calls", "cached_calls", "model_seconds", "lean_seconds",
                                                           "run_key", "utc")} for r in E])
        M._csv(d / "new_action_records.csv", [{"system": r["system"], "seed": r["seed"], "problem_id": r["problem_id"],
                                               **{f: h[f] for f in ("t", "action", "category_before", "category_after", "success", "tokens_out")},
                                               "sketch": h["detail"].get("sketch"), "reason": h["reason"][:120]} for r in E for h in r["history"]])
        ok = [r for r in E if r["solved"]]
        if ok:
            M._csv(d / "new_accepted_proofs_index.csv", [{"system": r["system"], "seed": r["seed"], "problem_id": r["problem_id"],
                                                          "proof_sha256": hashlib.sha256(r["final_code"].encode()).hexdigest(),
                                                          "found_by": r["history"][-1]["action"], "utc": r["utc"]} for r in ok])
            atomic_write_json(d.parent / "new_accepted_proofs.json", [{"problem_id": r["problem_id"], "system": r["system"], "seed": r["seed"],
                                                                       "code": r["final_code"]} for r in ok])
    if out["actions_new"]:
        M._csv(d / "new_actions_by_seed.csv", out["actions_new"])


def markdown(o: dict) -> str:
    L = ["# Stage 8C results", "", o["plan"]["status"], "", "Primary analysis: set `new_problems`, comparison M1 - B3 (all three seeds required). "
         "The same comparison in the other sets is reported with the same method but is not the primary test.", "",
         f"Blocks: {o['completeness']['summary']}", "",
         "| Block | Mode | Benchmark | Seed | Finished | Complete |", "|---|---|---|---|---|---|"]
    L += [f"| {u['block']} | {u['mode']} | {u['benchmark']} | {u['seed']} | {u['finished']} | {u['complete']} |" for u in o["completeness"]["units"]]
    for name, x in o["sets"].items():
        L += ["", f"## {name} ({x['theorems']} theorems: {x['composition']})", "",
              "| System | Seeds | Solved per seed | Micro solve rate | Macro solve rate | SD between seeds | Mean tokens | Tokens / solved |",
              "|---|---|---|---|---|---|---|---|"]
        L += [f"| {s} | {v['seeds']} | {v['solved_per_seed']} | {v['micro_solve_rate']:.4f} | {v['macro_solve_rate']:.4f} | {v['sd_between_seeds']} "
              f"| {v['mean_tokens']:.0f} | {v['tokens_per_solved']} |" for s, v in x["systems"].items()]
        if x["comparisons"]:
            L += ["", "| Comparison | Kind | Seeds | Complete | Micro difference (95 % CI) | Macro difference (95 % CI) | Permutation p | Holm "
                  "| Token difference (95 % CI) | Tokens-per-solved ratio (95 % CI) | Per seed (McNemar p) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for k, c in x["comparisons"].items():
                L.append(f"| {k} | {c['kind']} | {c['seeds']} | {c['complete']} | {c['solve_rate_difference']:+.4f} {c['solve_rate_difference_ci95']} "
                         f"| {c['macro']['difference']:+.4f} {c['macro']['ci95']} | {c['sign_flip_exact_p']} | {c.get('sign_flip_p_holm', '')} "
                         f"| {c['mean_token_difference']:+.0f} {c['mean_token_difference_ci95']} | {c['tokens_per_solved_ratio']} "
                         f"{c['tokens_per_solved_ratio_ci95']} | " + "; ".join(f"{s}: {v['solve_rate_difference']:+.3f} ({v['mcnemar_exact_p']})"
                                                                         for s, v in c["per_seed"].items()) + " |")
            p = x["comparisons"].get("M1 - B3")
            if p:
                L += ["", f"Primary-type comparison: {M.verdict(p)} After a failed first attempt: {p.get('after_failed_first_attempt')}. "
                      f"Seeds 202/303 only: {p.get('seeds_202_303_only')}. Between seeds: {p.get('seed_level')}"]
    for k in ("b3_breakdown_choices", "replan_and_retrieval_new", "checks"):
        L += ["", f"{k}: {json.dumps(o[k], ensure_ascii=False)}"]
    L += ["", "Micro averages weight every theorem equally, so they move with the share of each benchmark; macro averages weight every "
          "benchmark equally. A different overall solve rate in Stage 8C than in Stage 8B reflects the changed benchmark mix, not a "
          "change of the model. Success after selecting an action is descriptive, not a causal effect of the action.", "",
          "## Analysis plan", ""] + [f"- {k}: {v}" for k, v in o["plan"].items()]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ without a GPU
class _Offline:
    name = "offline"

    def __init__(self, desc: dict):
        self.desc = desc

    def describe(self) -> dict:
        return self.desc

    def healthy(self) -> bool:
        return False


def offline_lab(ws, root=None) -> R.Lab:
    """A Lab that can only read results: run keys come from the approved backend description, nothing is generated."""
    import types
    from pathlib import Path
    from .. import pipeline as pl
    from ..integrity import read_json, sha256_file
    from ..provenance import fingerprint
    appr = read_json(R.approval_path(types.SimpleNamespace(ws=ws)))
    lab = R.Lab.__new__(R.Lab)
    lab.ws, lab.verifier, lab.retriever = ws, None, None
    lab.cfg = lab.base_cfg = R.load_agent_config()
    lab.root = Path(root) if root else ws.cfg.drive_root / "experiments"
    lab.gen = types.SimpleNamespace(desc=appr["backend"], backend=_Offline(appr["backend"]), new_tokens=0, mem={})
    lab.hardware, lab.flush_seconds, lab._splits = {"name": "NVIDIA A100 (offline analysis)"}, 60.0, None
    lab.code_fp = fingerprint({f: sha256_file(Path(pl.__file__).parent / f) for f in R.AGENT_CODE})
    return lab


def power(lab: R.Lab, n_new: int, n_combined: int) -> dict:
    """Detectable effect for M1 - B3 from the Stage 8B theorem-level differences (seed means); normal approximation.
    Assumes new theorems behave like the old ones, which harder benchmarks probably do not (more theorems with no difference)."""
    rows, recs, _ = M.load(lab, "intermediate")
    ids = list(recs)
    d = np.array([st.fmean(rows["M1"][s][p]["solved"] - rows["B3"][s][p]["solved"] for s in SEEDS) for p in ids])
    sd = float(d.std(ddof=1))
    out = {"stage8b_theorems": len(ids), "sd_of_theorem_difference": round(sd, 4), "theorems_with_any_difference": int((d != 0).sum()),
           "observed_difference_8b": round(float(d.mean()), 4)}
    for k, n in (("original_143", len(ids)), ("new_problems", n_new), ("combined", n_combined)):
        se = sd / np.sqrt(n)
        out[k] = {"n": n, "standard_error_pp": round(100 * se, 2), "ci95_half_width_pp": round(196 * se, 2),
                  "detectable_difference_80pct_power_pp": round(280 * se, 2)}
    out["note"] = ("Precision only; not evidence for or against an effect. If many new theorems are never solved by either system, "
                   "the differences shrink and so does their spread; the detectable effect in percentage points then refers to a "
                   "population where most theorems cannot show any difference.")
    return out
