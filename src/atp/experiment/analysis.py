"""Automatic analysis of the test runs. Reads stored episodes only; nothing is generated and no statement is tuned to results.

Fixed in advance: the primary comparison is M1 against B3 (solve rate and generated tokens at the same budget); B1 and B2 are
secondary; ablations are compared with M1. Problems are the sampling unit; with one seed nothing can be said about seeds."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import random
import re
import statistics as st
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from ..agent import decompose as D
from ..integrity import atomic_write_json, atomic_write_text, read_json
from ..lean.verify import extract_block
from .runner import Lab, final_scope, goal_of, latest, select_test

BOOT, BOOT_SEED = 10000, 582
GRID = [1024, 2048, 4096, 6144, 8192, 12288, 16384, 20480, 24576, 28672, 32768]


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if not n:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided test on the discordant pairs."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def solved_at(r: dict, b: int, min_call: int = 1024) -> bool:
    """Would this episode also have been solved with budget b? Decisions do not depend on the remaining budget, so a smaller
    budget gives the same prefix, as long as every call could start (min_call tokens left) and its output fits."""
    if not r["solved"] or r["tokens_out"] > b:
        return False
    used = 0
    for h in r["history"]:
        for c in h["detail"].get("calls", []):
            if b - used < min_call:
                return False
            used += c["out"]
    return True


def bootstrap(pairs: list[tuple], strata: list[str], fn) -> list[float] | None:
    """95 % percentile interval; problems are resampled in pairs within each benchmark."""
    rng, groups = random.Random(BOOT_SEED), defaultdict(list)
    for p, s in zip(pairs, strata):
        groups[s].append(p)
    vals = []
    for _ in range(BOOT):
        v = fn([g[int(rng.random() * len(g))] for g in groups.values() for _ in g])
        if v is not None:
            vals.append(v)
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 4), round(vals[int(.975 * len(vals)) - 1], 4)] if len(vals) > BOOT * .9 else None


def system_summary(R: list[dict], budget: int) -> dict:
    H = [h for r in R for h in r["history"]]
    n, k, tok = len(R), sum(r["solved"] for r in R), sum(r["tokens_out"] for r in R)
    acts = {}
    for a in sorted({h["action"] for h in H}):
        x = [h for h in H if h["action"] == a]
        later = [h for h in x if h["t"] > 0]                   # the first attempt is the same call in every system
        acts[a] = {"n": len(x), "success": sum(h["success"] for h in x), "after_first_attempt": len(later),
                   "success_after_first_attempt": sum(h["success"] for h in later),
                   "mean_tokens": round(sum(h["tokens_out"] for h in x) / len(x), 1)}
    calls = [c for h in H for c in h["detail"].get("calls", [])]
    return {"episodes": n, "solved": k, "solve_rate": round(k / n, 4), "wilson95": wilson(k, n),
            "solved_by_first_attempt": sum(r["initial_solved"] for r in R), "total_tokens": tok, "mean_tokens": round(tok / n, 1),
            "median_tokens": st.median(r["tokens_out"] for r in R), "tokens_per_solved": round(tok / k, 1) if k else None,
            "mean_input_tokens": round(sum(r["tokens_in"] for r in R) / n, 1), "calls": len(calls),
            "truncated_by_call_limit_or_budget": sum(c["finish"] == "length" for c in calls),
            "standalone_model_seconds_mean": round(st.fmean(r["model_seconds"] for r in R), 1),
            "lean_seconds_mean": round(st.fmean(r["lean_seconds"] for r in R), 1),
            "calls_reused_from_other_runs": sum(r["cached_calls"] for r in R), "actions": acts,
            "final_error_of_unsolved": dict(Counter(r["history"][-1]["category_after"] for r in R if not r["solved"]).most_common()),
            "verifier_infra_failures": sum(r["verifier_infra_failures"] for r in R),
            "curve": {str(b): sum(solved_at(r, b) for r in R) for b in GRID if b <= budget}}


def compare(A: dict, B: dict, strata: dict) -> dict:
    """A minus B on the problems that both have finished."""
    ids = sorted(set(A) & set(B))
    pairs = [(A[p]["solved"], B[p]["solved"], A[p]["tokens_out"], B[p]["tokens_out"]) for p in ids]
    S, n = [strata[p] for p in ids], len(ids)
    b, c = sum(x and not y for x, y, _, _ in pairs), sum(y and not x for x, y, _, _ in pairs)

    def ratio(q):
        ka, kb = sum(x[0] for x in q), sum(x[1] for x in q)
        tb = sum(x[3] for x in q)
        return (sum(x[2] for x in q) / ka) / (tb / kb) if ka and kb and tb else None
    both = [x for x in pairs if x[0] and x[1]]
    r0 = ratio(pairs)
    return {"problems": n, "only_first_solved": b, "only_second_solved": c, "mcnemar_exact_p": round(mcnemar(b, c), 5),
            "solve_rate_difference": round((b - c) / n, 4),
            "solve_rate_difference_ci95": bootstrap(pairs, S, lambda q: sum(x[0] - x[1] for x in q) / len(q)),
            "mean_token_difference": round(sum(x[2] - x[3] for x in pairs) / n, 1),
            "mean_token_difference_ci95": bootstrap(pairs, S, lambda q: sum(x[2] - x[3] for x in q) / len(q)),
            "tokens_per_solved_ratio": round(r0, 4) if r0 else None, "tokens_per_solved_ratio_ci95": bootstrap(pairs, S, ratio),
            "solved_by_both": len(both), "mean_tokens_on_both_solved": [round(st.fmean(x[i] for x in both), 1) for i in (2, 3)] if both else None,
            "only_first_solved_ids": [p for p, x in zip(ids, pairs) if x[0] and not x[1]],
            "only_second_solved_ids": [p for p, x in zip(ids, pairs) if x[1] and not x[0]]}


def matched_solve_rate(curves: dict, n: int) -> dict:
    """Smallest budget on the grid at which each system reaches a level. Only levels that ALL systems reach are comparable."""
    top = {s: max(c.values()) for s, c in curves.items()}
    common = min(top.values())
    first = min(c[str(GRID[0])] for c in curves.values())
    levels = sorted({common, (common + first) // 2} - {0})
    return {"highest_level_reached_by_all": f"{common}/{n}", "highest_level_per_system": top,
            "budget_needed": {f"{k}/{n}": {s: next((int(b) for b, v in c.items() if v >= k), None) for s, c in curves.items()} for k in levels},
            "note": "Descriptive: read from the budget grid, no uncertainty estimate. Differences of one grid step are not meaningful. "
                    "No cost reduction is claimed at levels above the common maximum."}


def transitions(R: list[dict]) -> dict:
    out: dict = defaultdict(Counter)
    for r in R:
        for h in r["history"][1:]:
            out[f"{h['action']} on {h['category_before']}"]["SOLVED" if h["success"] else str(h["category_after"])] += 1
    return {k: dict(v.most_common()) for k, v in sorted(out.items())}


def replan_analysis(R: list[dict], cap: int) -> dict:
    H = [h for r in R for h in r["history"] if "sketch" in h["detail"]]
    sk = [(h, c) for h in H for c in h["detail"].get("calls", []) if c["kind"] == "SKETCH"]
    return {"sketches": len(sk), "result": dict(Counter((h["detail"]["sketch"] or "?").split(":")[0] for h, _ in sk)),
            "ended_by_itself": sum(c["finish"] == "stop" for _, c in sk),
            "cut_at_call_limit": sum(c["finish"] == "length" and c["grant"] == cap for _, c in sk),
            "cut_by_remaining_budget": sum(c["finish"] == "length" and c["grant"] != cap for _, c in sk),
            "lemmas_stated": sum(len(h["detail"].get("lemmas", [])) for h in H), "successes": sum(h["success"] for h in H),
            "mean_budget_left_before_sketch": round(st.fmean(h["detail"]["remaining"] + h["tokens_out"] for h in H), 1) if H else None}


def trajectories(rows: dict) -> list[dict]:
    """Chosen by a fixed rule: for M1 the first two problems in hash order of each kind, plus up to 6 M1/B3 disagreements."""
    def view(r):
        return {"problem": r["problem_id"], "system": r["system"], "solved": r["solved"], "stop": r["stop"], "tokens": r["tokens_out"],
                "steps": [{"action": h["action"], "before": h["category_before"], "after": h["category_after"], "tokens": h["tokens_out"],
                           "result": h["reason"][:200], "retrieved": h["detail"].get("retrieved"), "sketch": h["detail"].get("sketch"),
                           "scores": h["detail"].get("router")} for h in r["history"]], "proof": r["final_code"]}
    m, out = rows["M1"], []
    order = sorted(m, key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    for want in (lambda r: r["initial_solved"], lambda r: r["solved"] and not r["initial_solved"], lambda r: not r["solved"]):
        out += [view(m[p]) for p in order if want(m[p])][:2]
    dis = [p for p in order if rows["B3"][p]["solved"] != m[p]["solved"]][:6]
    return out + [view(rows[s][p]) for p in dis for s in ("M1", "B3")]


def analyse(lab: Lab, scope_name: str = "intermediate", seeds: list[int] | None = None, printer=print) -> dict:
    cal, scope = read_json(lab.root / "calibration_frozen.json"), final_scope(scope_name)
    seeds, B = seeds or scope["main"]["seeds"], scope["main"]["budget"]
    recs, cap = select_test(lab, scope["main"]), lab.cfg["common"]["caps"]["SKETCH"]
    strata = {p: r["dataset"] for p, r in recs.items()}
    parts = sorted(set(strata.values()))
    out = {"utc": _dt.datetime.utcnow().isoformat() + "Z", "scope": scope_name, "budget": B, "backend": lab.gen.desc, "seeds": {},
           "test_problems": dict(Counter(strata.values()))}
    for seed in seeds:
        rows, status = {}, {}
        for mode in ("main", "ablation"):
            sysn = scope[mode]["systems"]
            for r in latest(lab.results(mode), {s: lab.run_key(s, cal) for s in sysn}, B, set(recs)):
                if r["seed"] == seed:
                    rows.setdefault(r["system"], {})[r["problem_id"]] = r
            for s in sysn:
                status[s] = f"{len(rows.get(s, {}))}/{len(recs)}"
        full = [s for s in status if len(rows.get(s, {})) == len(recs)]
        rep: dict = {"finished": status, "systems": {}, "comparisons": {}}
        for s in full:
            R = [rows[s][p] for p in recs]
            rep["systems"][s] = {"all": system_summary(R, B), **{d: system_summary([r for r in R if r["dataset"] == d], B) for d in parts},
                                 "error_transitions": transitions(R), "replan": replan_analysis(R, cap)}
        for a, b in [("M1", s) for s in ("B3", "B1", "B2")] + [(s, "M1") for s in scope["ablation"]["systems"]]:
            if a in full and b in full:
                kind = "primary" if (a, b) == ("M1", "B3") else "secondary" if a == "M1" else "ablation"
                rep["comparisons"][f"{a} - {b}"] = {"kind": kind, **{
                    d: compare({p: r for p, r in rows[a].items() if d in ("all", r["dataset"])},
                               {p: r for p, r in rows[b].items() if d in ("all", r["dataset"])}, strata) for d in ("all", *parts)}}
        main = [s for s in scope["main"]["systems"] if s in full]
        if len(main) == len(scope["main"]["systems"]):
            rep["matched_solve_rate"] = matched_solve_rate({s: rep["systems"][s]["all"]["curve"] for s in main}, len(recs))
            rep["trajectories"] = trajectories(rows)
            dec = [h["detail"]["router"] for r in rows["B3"].values() for h in r["history"] if "q" in h["detail"].get("router", {})]
            rep["b3_router"] = {"decisions": len(dec), "chose_breakdown": sum(d["q"] < d["lambda"] * d["c"] for d in dec),
                                "problems_with_the_same_actions_as_B1": sum([h["action"] for h in rows["B3"][p]["history"]] ==
                                                                            [h["action"] for h in rows["B1"][p]["history"]] for p in recs)}
        out["seeds"][str(seed)] = rep
    out["notes"] = [
        "Every solved problem was accepted by the complete Lean check of the unchanged benchmark statement.",
        "Budgets count every generated token of a method, also when the call was reused from another method's identical call. "
        "Wall-clock time is not comparable between systems; standalone_model_seconds is the sum of the original call durations under load.",
        "Comparisons are at a matched budget. matched_solve_rate is a separate, descriptive view.",
        "p values and intervals are per comparison, without correction for multiple comparisons; the primary one is M1 - B3.",
        *(["One seed: variation between seeds cannot be estimated; intervals reflect the choice of problems only."] if len(seeds) == 1 else [])]
    d = lab.root / "analysis"
    atomic_write_json(d / "final_analysis.json", out)
    atomic_write_text(d / "final_analysis.md", to_markdown(out))
    atomic_write_json(d / "accepted_test_proofs.json", [
        {"problem_id": r["problem_id"], "system": r["system"], "seed": r["seed"], "code": r["final_code"]}
        for m in ("main", "ablation") for r in lab.results(m) if r["status"] == "OK" and r["solved"]])
    printer(to_markdown(out))
    return out


def to_markdown(out: dict) -> str:
    L = [f"# Test results (budget {out['budget']} generated tokens per problem, {out['test_problems']})", ""]
    for seed, rep in out["seeds"].items():
        L += [f"## Seed {seed}", f"Finished episodes: {rep['finished']}", "",
              "| System | Solved | 95 % CI | miniF2F | PutnamBench | Mean tokens | Tokens / solved | Actions (successes) |",
              "|---|---|---|---|---|---|---|---|"]
        for s, x in rep["systems"].items():
            a = x["all"]
            L.append(f"| {s} | {a['solved']}/{a['episodes']} | {a['wilson95']} | {x.get('minif2f', {}).get('solved')} "
                     f"| {x.get('putnambench', {}).get('solved')} | {a['mean_tokens']:.0f} | {a['tokens_per_solved']} | "
                     + ", ".join(f"{k} {v['n']} ({v['success']})" for k, v in a["actions"].items()) + " |")
        L += ["", "| Comparison | Only first / only second | Solve-rate difference (95 % CI) | McNemar p | Mean-token difference (95 % CI) "
              "| Tokens-per-solved ratio (95 % CI) |", "|---|---|---|---|---|---|"]
        for k, c in rep["comparisons"].items():
            a = c["all"]
            L.append(f"| {k} ({c['kind']}) | {a['only_first_solved']} / {a['only_second_solved']} | {a['solve_rate_difference']} "
                     f"{a['solve_rate_difference_ci95']} | {a['mcnemar_exact_p']} | {a['mean_token_difference']} {a['mean_token_difference_ci95']} "
                     f"| {a['tokens_per_solved_ratio']} {a['tokens_per_solved_ratio_ci95']} |")
        if rep["systems"]:
            L += ["", "Solved within a smaller budget:", "", "| Budget | " + " | ".join(rep["systems"]) + " |",
                  "|---" * (len(rep["systems"]) + 1) + "|"]
            L += [f"| {b} | " + " | ".join(str(x["all"]["curve"].get(str(b))) for x in rep["systems"].values()) + " |"
                  for b in GRID if b <= out["budget"]]
        for k in ("matched_solve_rate", "b3_router"):
            if k in rep:
                L += ["", f"{k}: {json.dumps(rep[k], ensure_ascii=False)}"]
        L += ["", "REPLAN: " + json.dumps({s: x["replan"] for s, x in rep["systems"].items() if x["replan"]["sketches"]}, ensure_ascii=False), ""]
    return "\n".join(L + ["Notes:"] + [f"- {n}" for n in out["notes"]] + [""])


# ------------------------------------------------------------------ development traces
def _named(names: list[str], text: str) -> list[str]:
    """Retrieved names in a text; `Real.` and `Nat.` may be left out because these namespaces are open in the benchmark header."""
    out = []
    for n in names:
        forms = "|".join(re.escape(x) for x in {n, re.sub(r"^(Real|Nat)\.", "", n)})
        if re.search(r"(?<![\w.'])(?:" + forms + r")(?![\w'])", text):
            out.append(n)
    return out


def development_diagnosis(lab: Lab, printer=print) -> dict:
    """Re-reads the saved development outputs (no generation): why sketches failed, and whether retrieved names were used."""
    path = lab.root / "diagnosis" / "development_traces.json"
    if path.exists():
        return read_json(path)
    dev = {r["name"]: r for r in lab.problems("dev").values()}
    saved = {d["key"]: d for v in list(lab.gen.mem.values()) for d in v}
    todo = [d for d in saved.values() if ":SKETCH:" in d["rid"] and d["rid"].split(":")[0] in dev]

    def one(d):
        g, res = goal_of(dev[d["rid"].split(":")[0]]), {}
        for flag in (False, True):
            try:
                res[flag] = f"valid: {len(D.build(g, d['text'], lab.verifier, 'dg', flag).targets)} lemmas"
            except D.SketchError as exc:
                res[flag] = str(exc)
        return {"problem": g.name, "tokens": d["n_out"], "limit": d["limit"], "finish": d["finish"], "before": res[False], "after": res[True],
                "code_blocks": d["text"].count("```lean"), "text": d["text"]}
    with ThreadPoolExecutor(4) as ex:
        sk = list(ex.map(one, todo))
    ret = {}
    for r in lab.results("pilot"):
        for h in r.get("history", []):
            if h["action"] == "RETRIEVE" and h["detail"].get("retrieved"):
                for c in h["detail"]["calls"]:
                    text = saved.get(c["key"], {}).get("text", "")
                    ret[c["key"]] = {"problem": r["problem_id"], "in_code": _named(h["detail"]["retrieved"], extract_block(text) or ""),
                                     "anywhere": _named(h["detail"]["retrieved"], text)}
    rep = {"sketches": sk, "retrieval": list(ret.values()), "summary": {
        "sketches": len(sk), "ended_by_itself": sum(x["finish"] == "stop" for x in sk),
        "before": dict(Counter(x["before"].split(":")[0] for x in sk)), "after": dict(Counter(x["after"].split(":")[0] for x in sk)),
        "retrieval_outputs": len(ret), "retrieved_name_in_code": sum(bool(x["in_code"]) for x in ret.values()),
        "retrieved_name_anywhere_in_output": sum(bool(x["anywhere"]) for x in ret.values())}}
    atomic_write_json(path, rep)
    printer("[diagnosis] " + json.dumps(rep["summary"], ensure_ascii=False))
    return rep
