"""Analysis of repeated runs (seeds) on the same theorems. Reads stored episodes only.

The theorem is the sampling unit. Results of one theorem under several seeds are first aggregated within the theorem; intervals
come from a bootstrap that resamples whole theorems (all seeds together, within each benchmark) and the test flips the sign of
whole theorem differences. Plain pooling of theorem-seed pairs as independent observations is never used."""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io
import json
import math
import statistics as st
from collections import Counter

import numpy as np

from ..integrity import atomic_write_json, atomic_write_text, read_json
from . import analysis as A
from .runner import Lab, final_scope, latest, select_test

BOOT, SEED = 10000, 582
T975 = {1: 12.706, 2: 4.303}
PRIMARY, SECONDARY = ("M1", "B3"), [("M1", "B1"), ("M1", "B2")]
PLAN = {
    "seeds": [101, 202, 303],
    "history": "Seed 101 was analysed before this plan was written; 202 and 303 were named as optional extension seeds before any test "
               "result existed. The decision to run them does not depend on significance. All completed seeds are reported.",
    "primary": "M1 - B3, solve rate at 32,768 generated tokens, averaged over the completed seeds. Test: exact two-sided sign-flip "
               "permutation test on the theorem-level sums of the paired differences. Interval: theorem-clustered paired bootstrap, "
               "stratified by benchmark, 10,000 resamples, 95 % percentile.",
    "secondary": "M1 - B1 and M1 - B2 (Holm within this family); for every comparison also generated tokens per problem and tokens per "
                 "solved theorem; per-benchmark results; results after a failed first attempt; ablations minus M1 (Holm within this family).",
    "sensitivity": "The primary comparison on the new seeds 202 and 303 alone.",
    "supplementary": "Exact McNemar test for each seed separately.",
    "exploratory": "Action, REPLAN and retrieval statistics; success-cost curves; budget needed for a matched solve rate; seed-level "
                   "t interval.",
    "scope_of_intervals": "Bootstrap intervals and permutation p values are conditional on the evaluated seeds and describe uncertainty "
                          "over theorems. The t interval over seed-level effects (two degrees of freedom for three seeds) is the only "
                          "statement about other seeds; it treats the theorems as fixed and is very imprecise.",
    "stopping": "Only GPU availability or the submission deadline may end the runs early.",
}


# ------------------------------------------------------------------ statistics
def sign_flip(d: list[int]) -> float:
    """Exact two-sided p value: every theorem's summed difference is equally likely to have either sign under the null."""
    dist = {0: 1}
    for x in (abs(int(v)) for v in d if v):
        new: dict = {}
        for s, n in dist.items():
            new[s + x] = new.get(s + x, 0) + n
            new[s - x] = new.get(s - x, 0) + n
        dist = new
    t = abs(sum(int(v) for v in d))
    return sum(n for s, n in dist.items() if abs(s) >= t) / sum(dist.values())


def sign_flip_mc(d: np.ndarray, n: int = 20000) -> float:
    rng = np.random.default_rng(SEED)
    d = d[d != 0].astype(float)
    if not len(d):
        return 1.0
    s = np.abs((rng.integers(0, 2, (n, len(d))) * 2 - 1) @ d)
    return float((1 + (s >= abs(d.sum()) - 1e-9).sum()) / (n + 1))


def weights(strata: list[str]) -> np.ndarray:
    """BOOT x theorems: how often each theorem is drawn; each benchmark keeps its size."""
    rng, g = np.random.default_rng(SEED), np.array(strata)
    W = np.zeros((BOOT, len(g)))
    for k in sorted(set(strata)):
        i = np.flatnonzero(g == k)
        W[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), BOOT)
    return W


def ci(v: np.ndarray) -> list[float] | None:
    ok = v[np.isfinite(v)]
    return [round(float(x), 5) for x in np.percentile(ok, [2.5, 97.5])] if len(ok) > .9 * len(v) else None


def holm(p: dict[str, float]) -> dict[str, float]:
    out, top, m = {}, 0.0, len(p)
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda x: x[1])):
        top = max(top, min(1.0, v * (m - i)))
        out[k] = round(top, 5)
    return out


def compare(a: dict, b: dict, seeds: list[int], ids: list[str], strata: dict) -> dict:
    """a minus b; a[seed][theorem] and b[seed][theorem] are episode records of the same theorems and seeds."""
    K, n = len(seeds), len(ids)

    def arr(x, f):
        return np.array([[float(f(x[s][p])) for s in seeds] for p in ids])
    sa, sb = arr(a, lambda r: r["solved"]), arr(b, lambda r: r["solved"])
    ta, tb = arr(a, lambda r: r["tokens_out"]), arr(b, lambda r: r["tokens_out"])
    W = weights([strata[p] for p in ids])
    D, T = (sa - sb).sum(1), (ta - tb).sum(1)

    def tps(w):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (w @ ta.sum(1) / (w @ sa.sum(1))) / (w @ tb.sum(1) / (w @ sb.sum(1)))
    ratio = float(tps(np.ones((1, n)))[0])
    eff = [float(x) for x in (sa - sb).mean(0)]
    win, lose = ((sa - sb) > 0).sum(0), ((sa - sb) < 0).sum(0)
    out = {
        "seeds": seeds, "theorems": n, "mean_solve_rates": [round(float(sa.mean()), 5), round(float(sb.mean()), 5)],
        "solve_rate_difference": round(float(D.sum() / (n * K)), 5), "solve_rate_difference_ci95": ci(W @ D / (n * K)),
        "sign_flip_exact_p": round(sign_flip([int(x) for x in D]), 5),
        "theorems_better_worse_equal": [int((D > 0).sum()), int((D < 0).sum()), int((D == 0).sum())],
        "theorem_seed_pairs_only_first_only_second": [int(win.sum()), int(lose.sum())],
        "relative_solve_rate": round(float(sa.sum() / sb.sum()), 4) if sb.sum() else None,
        "mean_token_difference": round(float(T.sum() / (n * K)), 1), "mean_token_difference_ci95": ci(W @ T / (n * K)),
        "mean_token_difference_sign_flip_p": round(sign_flip_mc(T), 5),
        "tokens_per_solved_ratio": round(ratio, 4) if math.isfinite(ratio) else None, "tokens_per_solved_ratio_ci95": ci(tps(W)),
        "per_seed": {str(s): {
            "solve_rate_difference": round(eff[j], 5), "only_first_only_second": [int(win[j]), int(lose[j])],
            "mcnemar_exact_p": round(A.mcnemar(int(win[j]), int(lose[j])), 5),
            "mean_token_difference": round(float((ta - tb)[:, j].mean()), 1),
            "tokens_per_solved_ratio": round(float(ta[:, j].sum() / sa[:, j].sum() / (tb[:, j].sum() / sb[:, j].sum())), 4)
            if sa[:, j].sum() and sb[:, j].sum() else None} for j, s in enumerate(seeds)}}
    if K > 1:
        sd = st.stdev(eff)
        h = T975.get(K - 1, 4.303) * sd / math.sqrt(K)
        out["seed_level"] = {"sd_of_effect": round(sd, 5), "t_interval95": [round(st.fmean(eff) - h, 5), round(st.fmean(eff) + h, 5)],
                             "signs": {"positive": sum(e > 0 for e in eff), "negative": sum(e < 0 for e in eff), "zero": sum(e == 0 for e in eff)}}
    # after a failed first attempt: that attempt is the same model call in both systems
    open_ = 1 - np.maximum(arr(a, lambda r: r["initial_solved"]), arr(b, lambda r: r["initial_solved"]))
    m = open_.sum(1)
    if m.sum():
        d2 = ((sa - sb) * open_).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot = (W @ d2) / (W @ m)
        out["after_failed_first_attempt"] = {
            "theorem_seed_pairs": int(m.sum()), "theorems": int((m > 0).sum()),
            "solved": [int((sa * open_).sum()), int((sb * open_).sum())],
            "difference": round(float(d2.sum() / m.sum()), 5), "difference_ci95": ci(boot)}
    return out


# ------------------------------------------------------------------ data
def load(lab: Lab, scope_name: str = "intermediate") -> tuple[dict, dict, dict]:
    """rows[system][seed][problem], the frozen problems and the mode of each system."""
    cal, scope = read_json(lab.root / "calibration_frozen.json"), final_scope(scope_name)
    recs, rows, modes = select_test(lab, scope["main"]), {}, {}
    for mode in ("main", "ablation"):
        for s in scope[mode]["systems"]:
            rows[s], modes[s] = {}, mode
        keys = {s: lab.run_key(s, cal) for s in scope[mode]["systems"]}
        for r in latest(lab.results(mode), keys, scope["main"]["budget"], set(recs)):
            rows[r["system"]].setdefault(r["seed"], {})[r["problem_id"]] = r
    return rows, recs, modes


def _calls(r: dict) -> list[dict]:
    return [c for h in r["history"] for c in h["detail"].get("calls", [])]


def digest(rows: dict, seed: int) -> str:
    """Identity of all stored results of one seed."""
    x = sorted([s, p, r["solved"], r["tokens_out"], r["run_key"], r["final_code"] or "", [c["key"] for c in _calls(r)]]
               for s, v in rows.items() for p, r in v.get(seed, {}).items())
    return hashlib.sha256(json.dumps(x, ensure_ascii=False).encode()).hexdigest()


def checks(rows: dict, seeds: list[int], budget: int) -> dict:
    """Token accounting, and evidence that the seeds are different samples."""
    E = [r for v in rows.values() for s in v.values() for r in s.values()]
    keys = {s: {c["key"] for r in E if r["seed"] == s for c in _calls(r)} for s in seeds}
    first = {s: {p: r["history"][0]["tokens_out"] for p, r in rows["B1"].get(s, {}).items()} for s in seeds}
    pairs = [(a, b) for i, a in enumerate(seeds) for b in seeds[i + 1:]]
    starts = [{_calls(rows[s][sd][p])[0]["key"] for s in rows if p in rows[s].get(sd, {})} for sd in seeds for p in rows["B1"].get(sd, {})]
    return {"episodes": len(E), "over_budget": sum(r["tokens_out"] > budget for r in E),
            "episode_tokens_differ_from_sum_of_calls": sum(r["tokens_out"] != sum(c["out"] for c in _calls(r)) for r in E),
            "verifier_infra_failures": sum(r["verifier_infra_failures"] for r in E),
            "model_calls_shared_between_seeds": {f"{a}/{b}": len(keys[a] & keys[b]) for a, b in pairs},
            "first_attempts_of_equal_length_between_seeds": {
                f"{a}/{b}": f"{sum(first[a][p] == first[b][p] for p in first[a] if p in first[b])}/{len(set(first[a]) & set(first[b]))}"
                for a, b in pairs},
            "first_attempt_not_identical_in_all_systems_of_a_seed": sum(len(x) > 1 for x in starts)}


def completeness(rows: dict, modes: dict, n: int, seeds: list[int]) -> dict:
    t = {str(sd): {s: len(rows[s].get(sd, {})) for s in rows} for sd in seeds}
    return {"utc": _dt.datetime.utcnow().isoformat() + "Z", "planned_episodes": n * len(rows) * len(seeds),
            "finished_episodes": sum(sum(v.values()) for v in t.values()), "problems_per_system_and_seed": n, "finished": t,
            "unfinished": [f"seed {sd}, {modes[s]}: {s} {t[str(sd)][s]}/{n}" for sd in seeds for s in rows if t[str(sd)][s] < n]}


def system_tables(rows: dict, full: dict, ids: list[str], strata: dict, parts: list[str]) -> tuple[list, list]:
    """Per system, seed and benchmark; and the same over seeds."""
    per, agg = [], []
    for s, seeds in full.items():
        for d in ("all", *parts):
            P, block = [p for p in ids if d in ("all", strata[p])], []
            for sd in seeds:
                R = [rows[s][sd][p] for p in P]
                k, tok, f = sum(r["solved"] for r in R), sum(r["tokens_out"] for r in R), sum(r["initial_solved"] for r in R)
                block.append({"system": s, "seed": sd, "benchmark": d, "problems": len(P), "solved": k, "solve_rate": round(k / len(P), 5),
                              "solved_by_first_attempt": f, "solved_after_failed_first_attempt": k - f, "failed_first_attempts": len(P) - f,
                              "total_tokens": tok, "mean_tokens": round(tok / len(P), 1), "tokens_per_solved": round(tok / k, 1) if k else None})
            per += block
            if not seeds:
                continue
            x, t = [b["solved"] / len(P) for b in block], [b["total_tokens"] / len(P) for b in block]
            K, W = len(seeds), weights([strata[p] for p in P])
            hits = np.array([sum(rows[s][sd][p]["solved"] for sd in seeds) for p in P], float)
            c = Counter(int(h) for h in hits)
            agg.append({"system": s, "benchmark": d, "seeds": " ".join(map(str, seeds)), "mean_solve_rate": round(st.fmean(x), 5),
                        "sd_between_seeds": round(st.stdev(x), 5) if K > 1 else None, "ci95_over_theorems": ci(W @ hits / (len(P) * K)),
                        "mean_tokens": round(st.fmean(t), 1), "sd_mean_tokens": round(st.stdev(t), 1) if K > 1 else None,
                        "tokens_per_solved": round(sum(b["total_tokens"] for b in block) / hits.sum(), 1) if hits.sum() else None,
                        "theorems_solved_under_k_seeds": {str(k): c.get(k, 0) for k in range(K + 1)}})
    return per, agg


def action_table(rows: dict, full: dict) -> list[dict]:
    out = []
    for s, seeds in full.items():
        for sd in seeds:
            H = [h for r in rows[s][sd].values() for h in r["history"]]
            for a in sorted({h["action"] for h in H}):
                x = [h for h in H if h["action"] == a]
                out.append({"system": s, "seed": sd, "action": a, "n": len(x), "share": round(len(x) / len(H), 4),
                            "successes": sum(h["success"] for h in x), "n_after_first_attempt": sum(h["t"] > 0 for h in x),
                            "successes_after_first_attempt": sum(h["success"] for h in x if h["t"] > 0),
                            "mean_tokens": round(st.fmean(h["tokens_out"] for h in x), 1)})
    return out


def replan_and_retrieval(rows: dict, full: dict, cap: int) -> tuple[dict, dict]:
    rep, ret = {}, {}
    for s, seeds in full.items():
        for sd in seeds:
            R = list(rows[s][sd].values())
            x = A.replan_analysis(R, cap)
            if x["sketches"]:
                won = Counter("sketch was already a complete proof" if h["detail"].get("sketch") == "complete_proof" else
                              "assembled from proved lemmas" for r in R for h in r["history"]
                              if h["success"] and h["action"] not in ("RETRY", "REPAIR", "RETRIEVE"))
                rep.setdefault(s, {})[str(sd)] = {**x, "successes_by_kind": dict(won)}
            H = [h for r in R for h in r["history"] if h["action"] == "RETRIEVE"]
            if H:
                ret.setdefault(s, {})[str(sd)] = {
                    "uses": len(H), "successes": sum(h["success"] for h in H),
                    "episodes": sum(any(h["action"] == "RETRIEVE" for h in r["history"]) for r in R),
                    "modes": dict(Counter(h["detail"].get("mode", "nothing retrieved") for h in H)),
                    "full_retrieved_name_in_code": sum(bool(h["detail"].get("used")) for h in H)}
    return rep, ret


# ------------------------------------------------------------------ everything
def analyse(lab: Lab, seeds: list[int], scope_name: str = "intermediate") -> dict:
    rows, recs, modes = load(lab, scope_name)
    ids, strata, B = list(recs), {p: r["dataset"] for p, r in recs.items()}, final_scope(scope_name)["main"]["budget"]
    parts, n = sorted(set(strata.values())), len(recs)
    full = {s: [sd for sd in seeds if len(rows[s].get(sd, {})) == n] for s in rows}
    per, agg = system_tables(rows, full, ids, strata, parts)
    rep, ret = replan_and_retrieval(rows, full, lab.cfg["common"]["caps"]["SKETCH"])
    out: dict = {"utc": _dt.datetime.utcnow().isoformat() + "Z", "plan": PLAN, "budget": B, "completeness": completeness(rows, modes, n, seeds),
                 "checks": checks(rows, seeds, B), "systems": agg, "systems_by_seed": per, "comparisons": {},
                 "actions": action_table(rows, full), "replan": rep, "retrieval": ret}
    for a, b in [PRIMARY, *SECONDARY, *((s, "M1") for s in rows if modes[s] == "ablation")]:
        both = [sd for sd in full[a] if sd in full[b]]
        if both:
            kind = "primary" if (a, b) == PRIMARY else "secondary" if a == "M1" else "ablation"
            out["comparisons"][f"{a} - {b}"] = {"kind": kind, **{
                d: compare(rows[a], rows[b], both, [p for p in ids if d in ("all", strata[p])], strata) for d in ("all", *parts)}}
    for kind in ("secondary", "ablation"):
        adj = holm({k: c["all"]["sign_flip_exact_p"] for k, c in out["comparisons"].items() if c["kind"] == kind})
        for k, v in adj.items():
            out["comparisons"][k]["all"]["sign_flip_p_holm"] = v
    new = [sd for sd in full["M1"] if sd in full["B3"] and sd != 101]
    if new:
        out["sensitivity_new_seeds_only"] = compare(rows["M1"], rows["B3"], new, ids, strata)
    curve = {s: {str(b): round(sum(A.solved_at(rows[s][sd][p], b) for sd in sds for p in ids) / (n * len(sds)), 5) for b in A.GRID if b <= B}
             for s, sds in full.items() if sds}
    out["curves"] = {"seeds": {s: full[s] for s in curve}, "mean_solve_rate": curve}
    main = [s for s in curve if modes[s] == "main"]
    if len(main) == 4 and len({tuple(full[s]) for s in main}) == 1:
        level = min(max(curve[s].values()) for s in main)
        out["matched_solve_rate"] = {
            "level": level, "budget_needed": {s: next(int(b) for b, v in curve[s].items() if v >= level) for s in main},
            "note": "Descriptive, read from the budget grid at the highest level reached by all; no uncertainty estimate."}
    d = lab.root / "analysis"
    out["markdown"] = to_markdown(out)
    try:
        figures(out, d / "figures")
    except ImportError as exc:
        out["figures"] = f"not drawn: {exc}"
    atomic_write_json(d / "multiseed_analysis.json", {k: v for k, v in out.items() if k != "markdown"})
    atomic_write_json(d / "completeness.json", out["completeness"])
    atomic_write_text(d / "multiseed_analysis.md", out["markdown"])
    write_tables(d / "tables", out, rows, seeds)
    return out


def _csv(path, rows: list[dict]) -> None:
    f = io.StringIO()
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic_write_text(path, f.getvalue())


def write_tables(d, out: dict, rows: dict, seeds: list[int]) -> None:
    _csv(d / "summary_by_seed.csv", out["systems_by_seed"])
    _csv(d / "summary_over_seeds.csv", [{**x, "theorems_solved_under_k_seeds": json.dumps(x["theorems_solved_under_k_seeds"])}
                                        for x in out["systems"]])
    _csv(d / "actions_by_seed.csv", out["actions"])
    flat = ("solve_rate_difference", "solve_rate_difference_ci95", "sign_flip_exact_p", "sign_flip_p_holm", "relative_solve_rate",
            "mean_token_difference", "mean_token_difference_ci95", "tokens_per_solved_ratio", "tokens_per_solved_ratio_ci95")
    _csv(d / "comparisons.csv", [{"comparison": k, "kind": c["kind"], "benchmark": b, "seeds": " ".join(map(str, c[b]["seeds"])),
                                  **{f: c[b].get(f) for f in flat}} for k, c in out["comparisons"].items() for b in c if b != "kind"])
    E = [r for v in rows.values() for sd in seeds for r in v.get(sd, {}).values()]
    _csv(d / "episodes.csv", [{f: r[f] for f in (
        "system", "seed", "problem_id", "dataset", "solved", "initial_solved", "stop", "tokens_out", "tokens_in", "n_calls", "cached_calls",
        "model_seconds", "lean_seconds", "run_key", "utc")} for r in E])
    _csv(d / "action_records.csv", [{
        "system": r["system"], "seed": r["seed"], "problem_id": r["problem_id"],
        **{f: h[f] for f in ("t", "action", "category_before", "category_after", "success", "tokens_out", "tokens_in", "cached_calls",
                             "truncated_calls", "lean_seconds")},
        "reason": h["reason"][:120], "sketch": h["detail"].get("sketch"), "retrieved": " ".join(h["detail"].get("retrieved") or []),
        "remaining": h["detail"].get("remaining")} for r in E for h in r["history"]])
    ok = [r for r in E if r["solved"]]
    if ok:
        _csv(d / "accepted_proofs_index.csv", [{
            "system": r["system"], "seed": r["seed"], "problem_id": r["problem_id"],
            "proof_sha256": hashlib.sha256(r["final_code"].encode()).hexdigest(),
            "verified": "complete Lean check of the unchanged statement; whitelisted axioms only", "found_by": r["history"][-1]["action"],
            "lean_seconds": r["lean_seconds"], "header_origin": r.get("header_origin"), "run_key": r["run_key"], "utc": r["utc"]} for r in ok])


def verdict(c: dict) -> str:
    i = c["solve_rate_difference_ci95"]
    if c["sign_flip_exact_p"] < .05 and i and (i[0] > 0 or i[1] < 0):
        return f"The solve rates differ on these seeds ({'M1 higher' if c['solve_rate_difference'] > 0 else 'M1 lower'})."
    return "No difference in solve rate is demonstrated. This is not evidence that the methods are equivalent."


def to_markdown(o: dict) -> str:
    q = o["completeness"]
    L = [f"# Multi-seed results ({o['budget']} generated tokens per problem)", "",
         f"Finished: {q['finished_episodes']}/{q['planned_episodes']} episodes. Unfinished: {'; '.join(q['unfinished']) or 'none'}", "",
         "Only system-seed blocks with all problems finished enter the tables.", "", "## Solve rate and cost", "",
         "| System | Benchmark | Seeds | Solved per seed | Mean solve rate | SD between seeds | 95 % CI (theorems) | Mean tokens | Tokens / solved |",
         "|---|---|---|---|---|---|---|---|---|"]
    for x in o["systems"]:
        ks = [str(y["solved"]) for y in o["systems_by_seed"] if y["system"] == x["system"] and y["benchmark"] == x["benchmark"]]
        L.append(f"| {x['system']} | {x['benchmark']} | {x['seeds']} | {', '.join(ks)} | {x['mean_solve_rate']:.4f} | {x['sd_between_seeds']} "
                 f"| {x['ci95_over_theorems']} | {x['mean_tokens']:.0f} | {x['tokens_per_solved']} |")
    L += ["", "## Paired comparisons (averaged over seeds, theorem as unit)", "",
          "| Comparison | Kind | Benchmark | Seeds | Solve-rate difference (95 % CI) | Permutation p | Holm | Token difference (95 % CI) "
          "| Tokens-per-solved ratio (95 % CI) |", "|---|---|---|---|---|---|---|---|---|"]
    for k, c in o["comparisons"].items():
        for b in (x for x in c if x != "kind"):
            x = c[b]
            L.append(f"| {k} | {c['kind']} | {b} | {len(x['seeds'])} | {x['solve_rate_difference']:+.4f} {x['solve_rate_difference_ci95']} "
                     f"| {x['sign_flip_exact_p']} | {x.get('sign_flip_p_holm', '')} | {x['mean_token_difference']:+.0f} "
                     f"{x['mean_token_difference_ci95']} | {x['tokens_per_solved_ratio']} {x['tokens_per_solved_ratio_ci95']} |")
    p = o["comparisons"].get("M1 - B3", {}).get("all")
    if p:
        L += ["", "## Primary comparison: M1 - B3", "", verdict(p), "",
              "| Seed | Only M1 / only B3 | Difference | McNemar p (supplementary) | Token difference | Tokens-per-solved ratio |",
              "|---|---|---|---|---|---|"]
        L += [f"| {s} | {x['only_first_only_second'][0]} / {x['only_first_only_second'][1]} | {x['solve_rate_difference']:+.4f} "
              f"| {x['mcnemar_exact_p']} | {x['mean_token_difference']:+.0f} | {x['tokens_per_solved_ratio']} |" for s, x in p["per_seed"].items()]
        L += ["", f"- Theorems better / worse / equal with M1: {p['theorems_better_worse_equal']}",
              f"- Between seeds: {p.get('seed_level', 'one seed only, not estimable')}",
              f"- After a failed first attempt: {p.get('after_failed_first_attempt')}"]
        if "sensitivity_new_seeds_only" in o:
            x = o["sensitivity_new_seeds_only"]
            L.append(f"- New seeds only {x['seeds']}: {x['solve_rate_difference']:+.4f} {x['solve_rate_difference_ci95']}, permutation p "
                     f"{x['sign_flip_exact_p']}, tokens-per-solved ratio {x['tokens_per_solved_ratio']} {x['tokens_per_solved_ratio_ci95']}")
    L += ["", "## Exploratory", "",
          "| System | Seed | Action | Uses | Successes | Uses after first attempt | Successes after first attempt | Mean tokens |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {x['system']} | {x['seed']} | {x['action']} | {x['n']} | {x['successes']} | {x['n_after_first_attempt']} "
          f"| {x['successes_after_first_attempt']} | {x['mean_tokens']:.0f} |" for x in o["actions"]]
    c = o["curves"]["mean_solve_rate"]
    if c:
        L += ["", "Mean solve rate within a smaller budget:", "", "| Budget | " + " | ".join(c) + " |", "|---" * (len(c) + 1) + "|"]
        L += [f"| {b} | " + " | ".join(f"{v[b]:.4f}" for v in c.values()) + " |" for b in next(iter(c.values()))]
    for k in ("matched_solve_rate", "replan", "retrieval", "checks"):
        L += ["", f"{k}: {json.dumps(o.get(k), ensure_ascii=False)}"]
    return "\n".join(L + ["", "## Frozen analysis plan and limits", ""] + [f"- {k}: {v}" for k, v in o["plan"].items()] + [
        "- Three seeds give only a rough idea of the variation between seeds.",
        "- Calls that are identical in several systems are generated once per seed and charged to every system that uses them.", ""])


def figures(o: dict, d) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    d.mkdir(parents=True, exist_ok=True)
    ink, soft, color = "#191919", "#666666", {"B1": "#257de0", "B2": "#f47230", "B3": "#00b894", "M1": "#f2a600"}

    def axes(w, h):
        f = Figure((w, h), dpi=200, facecolor="white")
        FigureCanvasAgg(f)
        ax = f.add_subplot()
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(colors=soft, labelsize=8, length=0)
        return f, ax
    c = {s: v for s, v in o["curves"]["mean_solve_rate"].items() if s in color}
    if c:
        f, ax = axes(6.2, 3.8)
        for s, v in c.items():                                  # dashes and markers: B1 and B3 can lie on top of each other
            ax.plot([int(b) / 1024 for b in v], [100 * y for y in v.values()], color=color[s], lw=2, ls="--" if s == "B3" else "-",
                    marker={"B1": "o", "B2": "s", "B3": "x", "M1": "^"}[s], ms=6, mec=color[s] if s == "B3" else "white", mew=1.5 if s == "B3" else .8,
                    label=f"{s} (seeds: {len(o['curves']['seeds'][s])})")
        ax.grid(axis="y", color="#e6e6e6", lw=.7)
        ax.set_axisbelow(True)
        ax.set_ylim(0)
        ax.set_xlabel("Generated-token budget per problem (x 1,024)", color=soft, fontsize=8)
        ax.set_ylabel("Problems solved (%), mean over seeds", color=soft, fontsize=8)
        ax.set_title("Cumulative success within the token budget", loc="left", color=ink, fontsize=10)
        ax.legend(frameon=False, fontsize=8, labelcolor=soft, loc="lower right")
        f.savefig(d / "success_cost_curve.png", bbox_inches="tight")
    C = list(o["comparisons"].items())
    if C:
        f, ax = axes(6.2, 1.2 + .42 * len(C))
        for i, (_, x) in enumerate(C):
            x, y = x["all"], len(C) - i
            lo, hi = x["solve_rate_difference_ci95"] or [x["solve_rate_difference"]] * 2
            ax.plot([100 * lo, 100 * hi], [y, y], color=color["B1"], lw=2, solid_capstyle="round")
            ax.plot(100 * x["solve_rate_difference"], y, "o", ms=8, color=color["B1"], mec="white", mew=1.5,
                    label=None if i else "mean over seeds, 95 % CI over theorems")
            ax.plot([100 * e["solve_rate_difference"] for e in x["per_seed"].values()], [y - .27] * len(x["per_seed"]), "|", ms=7, mew=1.6,
                    color=soft, label=None if i else "single seeds")
        ax.axvline(0, color="#999999", lw=1, zorder=0)
        ax.set_yticks(range(len(C), 0, -1))
        ax.set_yticklabels([k + (" (primary)" if x["kind"] == "primary" else "") for k, x in C])
        ax.set_ylim(.4, len(C) + .6)
        ax.set_xlabel("Difference in solve rate (percentage points)", color=soft, fontsize=8)
        ax.set_title("Paired differences at the full budget", loc="left", color=ink, fontsize=10, pad=20)
        ax.legend(frameon=False, fontsize=7, labelcolor=soft, loc="lower left", bbox_to_anchor=(-.01, 1.0), ncol=2, borderaxespad=0)
        f.savefig(d / "paired_differences.png", bbox_inches="tight")
