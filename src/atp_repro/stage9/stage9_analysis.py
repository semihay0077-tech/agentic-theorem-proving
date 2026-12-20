"""Stage 9: independent final audit and statistical analysis (CPU only, memory-light).

Reads the raw episode records directly from the two result bundles (never modified):
  --b8b  final_results_bundle (1).zip   Stage 7/8B: original 143 problems, 8 systems, seeds 101/202/303
  --b8c  stage8c_results_bundle.zip     Stage 8C: 385 new problems, 8 systems, seeds 101/202/303, manifests
  --repo agentic-atp                    frozen source (only for the record checksum and the Stage 8B digest definition)
Writes results/stage9_results.json and tables/*.csv. Figures: stage9_figures.py.

  python stage9_analysis.py --b8b "../final_results_bundle (1).zip" --b8c ../stage8c_results_bundle.zip --repo ../agentic-atp --out .
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SEEDS = [101, 202, 303]
MAIN = ["B1", "B2", "B3", "M1"]
ABL = ["M1_no_cost", "M1_no_repair", "M1_no_retrieve", "M1_no_error_features"]
SYSTEMS = MAIN + ABL
BENCH = ["minif2f", "putnambench", "proofnet", "matholympiad"]
BUDGET = 32768
B = 10000
RNG_SEED = 20261219
IMO = "matholympiad/Imo1982P4"


# ============================================================== loading
def slim_history(h):
    out = []
    for r in h:
        d = r.get("detail") or {}
        out.append({"a": r["action"], "kb": r["category_before"], "ka": r["category_after"], "tok": r["tokens_out"],
                    "ok": r["success"], "why": r["reason"], "calls": r["calls"], "cached": r.get("cached_calls", 0),
                    "keys": [(c.get("key"), c.get("out"), c.get("grant"), c.get("kind")) for c in d.get("calls", [])],
                    "sketch": d.get("sketch"), "resumed": d.get("resumed"), "proven": len(d.get("proven") or []),
                    "lemmas": len(d.get("lemmas") or []), "mode": d.get("mode"), "retrieved": len(d.get("retrieved") or []),
                    "used": len(d.get("used") or []), "router": d.get("router"), "lean_s": r.get("lean_seconds", 0.0),
                    "improved": r.get("improved"), "same": r.get("same_error"), "terminated": "terminated_target" in d})
    return out


def read_parts(zf: zipfile.ZipFile, prefix: str, crc, stage: str, mode: str):
    """Yields (full record) for valid lines of every part file under `prefix`."""
    bad = 0
    for n in sorted(x for x in zf.namelist() if x.startswith(prefix) and x.endswith(".jsonl.gz")):
        with gzip.open(io.BytesIO(zf.read(n)), "rt", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if crc(rec["d"]) != rec["c"]:
                    bad += 1
                    continue
                yield rec["d"], n
    if bad:
        print(f"WARNING {stage}/{mode}: {bad} records failed their checksum", file=sys.stderr)


def load(args):
    sys.path.insert(0, str(Path(args.repo) / "src"))
    from atp.experiment.store import _crc
    from atp.experiment import multiseed
    zb, zc = zipfile.ZipFile(args.b8b), zipfile.ZipFile(args.b8c)
    man = {k: json.loads(zc.read(f"stage8c/manifests/{k}.json")) for k in ("original_143", "new_problems", "expanded")}
    appr = {"8B": json.loads(zb.read("review/main_experiment_approval.json")),
            "8C": json.loads(zc.read("review/main_experiment_approval.json"))}
    cal = json.loads(zb.read("experiments/calibration_frozen.json"))
    fp8b = json.loads(zc.read("stage8c/stage8b_fingerprint.json"))
    raw_counts, all_status = Counter(), Counter()
    latest = {}
    full8b = defaultdict(lambda: defaultdict(dict))         # for the Stage 8B digest (full records, original problems only)
    sources = [("8B", "main", zb, "experiments/main/episodes/"), ("8B", "ablation", zb, "experiments/ablation/episodes/"),
               ("8C", "main", zc, "stage8c/experiments/main/episodes/"), ("8C", "ablation", zc, "stage8c/experiments/ablation/episodes/")]
    for stage, mode, zf, pre in sources:
        for d, part in read_parts(zf, pre, _crc, stage, mode):
            raw_counts[(stage, mode)] += 1
            all_status[(stage, d.get("status"))] += 1
            if d.get("status") != "OK" or d.get("budget") != BUDGET or d["system"] not in SYSTEMS or d["seed"] not in SEEDS:
                continue
            k = (stage, d["system"], d["seed"], d["problem_id"])
            slim = {f: d.get(f) for f in ("problem_id", "system", "seed", "budget", "solved", "stop", "tokens_out", "tokens_in",
                                          "n_calls", "dataset", "run_key", "initial_solved", "verifier_infra_failures",
                                          "wall_seconds", "model_seconds", "lean_seconds", "cached_calls", "utc")}
            slim.update(stage=stage, mode=mode, part=part, h=slim_history(d["history"]), final_code=d.get("final_code"))
            latest.setdefault(k, []).append(slim)
            if stage == "8B":
                full8b[d["system"]][d["seed"]][d["problem_id"]] = d
    return dict(man=man, appr=appr, cal=cal, fp8b=fp8b, raw_counts=raw_counts, status=all_status, latest=latest,
                full8b=full8b, multiseed=multiseed, zc=zc, zb=zb)


# ============================================================== statistics
def p_sign_flip(signed):
    """Two-sided exact sign-flip (paired permutation) test on integer theorem-level differences; zeros drop out."""
    vals = [int(x) for x in signed if x]
    if not vals:
        return 1.0
    obs = abs(sum(vals))
    dist = {0: 1}
    for x in vals:
        nd = defaultdict(int)
        for s, c in dist.items():
            nd[s + abs(x)] += c
            nd[s - abs(x)] += c
        dist = nd
    return min(1.0, sum(c for s, c in dist.items() if abs(s) >= obs) / 2 ** len(vals))


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda x: x[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


class Boot:
    """Theorem-clustered bootstrap, stratified by benchmark; the same resamples for every statistic of one set."""

    def __init__(self, strata: list[str], b=B, seed=RNG_SEED):
        rng = np.random.default_rng(seed)
        self.n = len(strata)
        self.W = np.zeros((b, self.n), dtype=np.int32)
        groups = defaultdict(list)
        for i, s in enumerate(strata):
            groups[s].append(i)
        self.groups = {k: np.array(v) for k, v in groups.items()}
        for k, idx in self.groups.items():
            draws = rng.integers(0, len(idx), size=(b, len(idx)))
            for j in range(len(idx)):                    # count occurrences without a (b x n x n) array
                np.add.at(self.W, (np.arange(b), idx[draws[:, j]]), 1)

    def mean(self, x):
        return self.W @ x / self.W.sum(1)

    def ratio(self, num, den):
        d = self.W @ den
        return np.where(d > 0, (self.W @ num) / np.where(d > 0, d, 1), np.nan)

    def macro(self, x):
        return np.mean([self.W[:, g] @ x[g] / self.W[:, g].sum(1) for g in self.groups.values()], axis=0)


def ci(a):
    a = a[~np.isnan(a)]
    return [round(float(np.percentile(a, 2.5)), 5), round(float(np.percentile(a, 97.5)), 5)]


# ============================================================== episode tables
def select(L):
    """One record per (stage, system, seed, problem): the latest valid one; duplicates are counted."""
    sel, dups = {}, 0
    for k, v in L["latest"].items():
        dups += len(v) - 1
        sel[k] = max(v, key=lambda r: r["utc"] or "")
    return sel, dups


def build_matrix(sel, man):
    """E[system][seed][problem] = episode (both stages merged; original problems from 8B, new from 8C)."""
    orig = {r["problem_id"] for r in man["original_143"]["problems"]}
    new = {r["problem_id"] for r in man["new_problems"]["problems"]}
    E = defaultdict(lambda: defaultdict(dict))
    misplaced = []
    for (stage, s, sd, p), r in sel.items():
        if (stage == "8B" and p not in orig) or (stage == "8C" and p not in new):
            misplaced.append((stage, s, sd, p))
            continue
        E[s][sd][p] = r
    return E, misplaced


def arrays(E, ids, systems=SYSTEMS):
    """solved[s] (n x 3), tokens[s] (n x 3)."""
    S = {s: np.array([[int(E[s][sd][p]["solved"]) for sd in SEEDS] for p in ids]) for s in systems}
    T = {s: np.array([[E[s][sd][p]["tokens_out"] for sd in SEEDS] for p in ids], dtype=float) for s in systems}
    return S, T


def summarise(E, ids, ds, systems=SYSTEMS):
    S, T = arrays(E, ids, systems)
    out = {}
    for s in systems:
        per_seed = S[s].sum(0).tolist()
        rates = [x / len(ids) for x in per_seed]
        bench = {b: float(S[s][[i for i, d in enumerate(ds) if d == b]].mean()) for b in BENCH if b in ds}
        out[s] = {"solved_per_seed": per_seed, "micro_solve_rate": round(float(S[s].mean()), 5),
                  "macro_solve_rate": round(float(np.mean(list(bench.values()))), 5),
                  "per_benchmark": {k: round(v, 5) for k, v in bench.items()},
                  "sd_between_seeds": round(float(np.std(rates, ddof=1)), 5),
                  "mean_tokens": round(float(T[s].mean()), 1),
                  "tokens_per_solved": round(float(T[s].sum() / max(1, S[s].sum())), 1),
                  "solved_theorems_any_seed": int((S[s].sum(1) > 0).sum())}
    return out, S, T


def compare(a, b, S, T, ds, boot: Boot, initial=None):
    da, db = S[a].mean(1), S[b].mean(1)
    d = da - db
    t3 = (S[a].sum(1) - S[b].sum(1))
    res = {"theorems": len(d), "solve_rate": [round(float(da.mean()), 5), round(float(db.mean()), 5)],
           "difference": round(float(d.mean()), 5), "difference_ci95": ci(boot.mean(d)),
           "relative_change": round(float(da.mean() / db.mean() - 1), 5) if db.mean() else None,
           "sign_flip_exact_p": round(p_sign_flip(t3), 6),
           "better_worse_equal": [int((t3 > 0).sum()), int((t3 < 0).sum()), int((t3 == 0).sum())]}
    bench = sorted(set(ds), key=BENCH.index)
    if len(bench) > 1:
        res["macro_difference"] = round(float(np.mean([d[[i for i, x in enumerate(ds) if x == k]].mean() for k in bench])), 5)
        res["macro_difference_ci95"] = ci(boot.macro(d))
    ta, tb = T[a].mean(1), T[b].mean(1)
    res["mean_tokens"] = [round(float(ta.mean()), 1), round(float(tb.mean()), 1)]
    res["mean_token_difference"] = round(float((ta - tb).mean()), 1)
    res["mean_token_difference_ci95"] = ci(boot.mean(ta - tb))
    tpa, tpb = T[a].sum() / S[a].sum(), T[b].sum() / S[b].sum()
    res["tokens_per_solved"] = [round(float(tpa), 1), round(float(tpb), 1)]
    res["tokens_per_solved_ratio"] = round(float(tpa / tpb), 5)
    ra = boot.ratio(T[a].sum(1), S[a].sum(1).astype(float))
    rb = boot.ratio(T[b].sum(1), S[b].sum(1).astype(float))
    res["tokens_per_solved_ratio_ci95"] = ci(ra / rb)
    res["per_seed"] = {}
    for j, sd in enumerate(SEEDS):
        x, y = S[a][:, j], S[b][:, j]
        bb, cc = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        res["per_seed"][sd] = {"solved": [int(x.sum()), int(y.sum())], "difference": round(float((x - y).mean()), 5),
                               "only_a_only_b": [bb, cc], "mcnemar_exact_p": round(mcnemar(bb, cc), 5),
                               "tokens_per_solved_ratio": round(float((T[a][:, j].sum() / x.sum()) / (T[b][:, j].sum() / y.sum())), 5)}
    eff = [res["per_seed"][sd]["difference"] for sd in SEEDS]
    m, sdv = float(np.mean(eff)), float(np.std(eff, ddof=1))
    res["seed_level"] = {"mean": round(m, 5), "sd": round(sdv, 5), "t_interval95": [round(m - 4.303 * sdv / math.sqrt(3), 5),
                                                                                   round(m + 4.303 * sdv / math.sqrt(3), 5)],
                         "signs": [sum(e > 0 for e in eff), sum(e < 0 for e in eff), sum(e == 0 for e in eff)]}
    if initial is not None:                                  # conditional on a failed shared first attempt
        mask = ~initial
        xa, xb = S[a][mask], S[b][mask]
        res["after_failed_first_attempt"] = {"theorem_seed_pairs": int(mask.sum()), "solved": [int(xa.sum()), int(xb.sum())],
                                             "rate": [round(float(xa.mean()), 5), round(float(xb.mean()), 5)],
                                             "difference": round(float(xa.mean() - xb.mean()), 5)}
    return res


# ============================================================== analyses
def sets_of(man):
    orig = [(r["problem_id"], r["dataset"]) for r in man["original_143"]["problems"]]
    new = [(r["problem_id"], r["dataset"]) for r in man["new_problems"]["problems"]]
    allp = orig + new
    sets = {"original_143": orig, "new_385": new, "combined_528": allp}
    for b in BENCH:
        sets[f"benchmark:{b}"] = [x for x in allp if x[1] == b]
    sets["new:minif2f"] = [x for x in new if x[1] == "minif2f"]
    sets["original:minif2f"] = [x for x in orig if x[1] == "minif2f"]
    return sets


def analyse_set(E, items, initial_all):
    ids, ds = [p for p, _ in items], [d for _, d in items]
    summ, S, T = summarise(E, ids, ds)
    boot = Boot(ds)
    init = np.array([[bool(E["M1"][sd][p]["initial_solved"]) for sd in SEEDS] for p in ids])
    comps = {}
    for a, b, kind in [("M1", "B3", "primary"), ("M1", "B1", "secondary"), ("M1", "B2", "secondary"),
                       *[(x, "M1", "ablation") for x in ABL], ("B2", "B3", "descriptive")]:
        comps[f"{a} - {b}"] = {"kind": kind, **compare(a, b, S, T, ds, boot, init)}
    comps_holm_sec = holm({k: v["sign_flip_exact_p"] for k, v in comps.items() if v["kind"] == "secondary"})
    comps_holm_abl = holm({k: v["sign_flip_exact_p"] for k, v in comps.items() if v["kind"] == "ablation"})
    for k, v in comps.items():
        v["holm"] = comps_holm_sec.get(k, comps_holm_abl.get(k))
    return {"n": len(ids), "counts": dict(Counter(ds)), "systems": summ, "comparisons": comps}, S, T, ds, ids


def cost_curves(E, items, systems=SYSTEMS, step=1024):
    ids = [p for p, _ in items]
    grid = list(range(step, BUDGET + 1, step))
    out = {}
    solve_tok = {}
    for s in systems:
        x = np.array([[E[s][sd][p]["tokens_out"] if E[s][sd][p]["solved"] else np.inf for sd in SEEDS] for p in ids])
        solve_tok[s] = x
        out[s] = [round(float((x <= g).mean()), 5) for g in grid]
    return grid, out, solve_tok


def matched(grid, curves, a="M1", b="B3"):
    """Smallest budget at which `a` reaches `b`'s final rate (and vice versa). Descriptive (anytime curves)."""
    def first(curve, target):
        return next((g for g, v in zip(grid, curve) if v >= target - 1e-12), None)
    return {f"{a}_budget_to_reach_{b}_final_rate": first(curves[a], curves[b][-1]),
            f"{b}_budget_to_reach_{a}_final_rate": first(curves[b], curves[a][-1]),
            f"{a}_final": curves[a][-1], f"{b}_final": curves[b][-1]}


def physical_tokens(E, items, stage_ids):
    """Logical tokens (charged to each system) vs physical generation (each distinct shared call once), per seed."""
    out = {}
    for sd in SEEDS:
        keys, logical = {}, 0
        for s in SYSTEMS:
            for p in stage_ids:
                r = E[s][sd][p]
                logical += r["tokens_out"]
                for h in r["h"]:
                    for k, o, g, kind in h["keys"]:
                        keys[k] = o
        out[sd] = {"logical_tokens_all_systems": int(logical), "physical_generated_tokens": int(sum(keys.values())),
                   "distinct_calls": len(keys), "sharing_factor": round(logical / max(1, sum(keys.values())), 3)}
    return out


def actions(E, items):
    """Action counts (after the shared first attempt), per system, seed and benchmark; action-conditional success."""
    ds = dict(items)
    rows = []
    for s in SYSTEMS:
        for sd in SEEDS:
            for p, d in items:
                r = E[s][sd][p]
                for i, h in enumerate(r["h"]):
                    if i == 0:
                        continue
                    rows.append((s, sd, d, h["a"], h["kb"] or "-", h["ok"], h["tok"], h["why"], h["calls"]))
    tab = defaultdict(lambda: {"n": 0, "success": 0, "tokens": 0, "no_call": 0})
    for s, sd, d, a, kb, ok, tok, why, calls in rows:
        for key in [(s, "all", "all", a), (s, sd, "all", a), (s, "all", d, a)]:
            t = tab[key]
            t["n"] += 1; t["success"] += int(ok); t["tokens"] += tok; t["no_call"] += int(calls == 0)
    bycat = defaultdict(lambda: {"n": 0, "success": 0})
    for s, sd, d, a, kb, ok, tok, why, calls in rows:
        for key in [(s, "all", a, kb), (s, d, a, kb)]:
            bycat[key]["n"] += 1; bycat[key]["success"] += int(ok)
    return tab, bycat, rows


def replan_breakdown(E, items):
    """M1-family REPLAN and B3 SKETCH/LEMMA/ASSEMBLE outcomes; sketch-as-complete-proof vs assembled-from-lemmas."""
    out = defaultdict(Counter)
    solved_by = defaultdict(Counter)
    for s in SYSTEMS:
        for sd in SEEDS:
            for p, d in items:
                r = E[s][sd][p]
                h = r["h"]
                for i, x in enumerate(h):
                    if x["a"] == "REPLAN":
                        if x["why"] == "out_of_budget":
                            k = "out_of_budget"
                        elif x["sketch"] == "complete_proof":
                            k = "sketch_was_complete_proof"
                        elif x["why"] == "verified":
                            k = "assembled_from_proved_lemmas"
                        elif str(x["why"]).startswith("invalid_sketch"):
                            k = "invalid_sketch:" + re.sub(r"[:(].*", "", str(x["why"])[15:]).strip()[:40]
                        elif x["why"] == "lemma_unproven":
                            k = "lemma_unproven"
                        elif str(x["why"]).startswith("assembly_failed"):
                            k = "assembly_failed"
                        else:
                            k = "other:" + str(x["why"])[:40]
                        out[s][k] += 1
                    if x["a"] == "SKETCH":
                        k = "sketch_was_complete_proof" if x["sketch"] == "complete_proof" else \
                            "valid_breakdown" if x["sketch"] == "valid" else \
                            "out_of_budget" if x["why"] == "out_of_budget" else "invalid_sketch:" + re.sub(r"[:(].*", "", str(x["sketch"] or x["why"])).strip()[:40]
                        out[s]["B3_" + k] += 1
                    if x["a"] == "ASSEMBLE":
                        out[s]["B3_assembly_" + ("verified" if x["ok"] else "failed")] += 1
                    if x["a"] == "LEMMA":
                        out[s]["B3_lemma_" + ("proven" if x["why"] == "lemma_proven" else "failed")] += 1
                if r["solved"]:
                    last = h[-1]
                    tag = last["a"]
                    if last["a"] == "REPLAN":
                        tag = "REPLAN(sketch=complete proof)" if last["sketch"] == "complete_proof" else "REPLAN(assembled lemmas)"
                    if last["a"] == "SKETCH":
                        tag = "SKETCH(complete proof)"
                    if last["a"] == "RETRY" and len(h) == 1:
                        tag = "shared first attempt"
                    solved_by[s][tag] += 1
    return {k: dict(v) for k, v in out.items()}, {k: dict(v) for k, v in solved_by.items()}


def router_stats(E, items, systems=("M1",) + tuple(ABL)):
    """How often each action was eligible, chosen, and its mean gain/cost/score when eligible (M1 family)."""
    out = {}
    for s in systems:
        el, ch, g, c, sc = Counter(), Counter(), defaultdict(list), defaultdict(list), defaultdict(list)
        for sd in SEEDS:
            for p, _ in items:
                for x in E[s][sd][p]["h"][1:]:
                    rt = x.get("router")
                    if not isinstance(rt, dict):
                        continue
                    ch[x["a"]] += 1
                    for a, v in rt.items():
                        if isinstance(v, dict):
                            el[a] += 1; g[a].append(v["gain"]); c[a].append(v["cost"]); sc[a].append(v["score"])
        out[s] = {a: {"eligible": el[a], "chosen": ch[a], "chosen_when_eligible": round(ch[a] / el[a], 4) if el[a] else None,
                      "mean_gain": round(float(np.mean(g[a])), 5) if g[a] else None,
                      "mean_cost": round(float(np.mean(c[a])), 1) if c[a] else None,
                      "mean_score": float(np.mean(sc[a])) if sc[a] else None} for a in ("RETRY", "REPAIR", "RETRIEVE", "REPLAN")}
    return out


# ============================================================== integrity audit
def integrity(L, sel, dups, E, misplaced, man):
    A = {}
    orig = [r["problem_id"] for r in man["original_143"]["problems"]]
    new = [r["problem_id"] for r in man["new_problems"]["problems"]]
    stmt = {r["problem_id"]: r["formal_statement"] for r in man["original_143"]["problems"] + man["new_problems"]["problems"]}
    A["raw_valid_records"] = {f"{a}/{b}": n for (a, b), n in L["raw_counts"].items()}
    A["status_counts"] = {f"{a}/{b}": n for (a, b), n in L["status"].items()}
    A["selected_episodes"] = len(sel)
    A["expected_episodes"] = 143 * 8 * 3 + 385 * 8 * 3
    A["superseded_or_duplicate_ok_records"] = dups
    A["episodes_outside_their_manifest"] = len(misplaced)
    grid_missing = [(s, sd, p) for s in SYSTEMS for sd in SEEDS for p in orig + new if p not in E[s][sd]]
    A["missing_cells"] = len(grid_missing)
    A["problem_sets_identical_across_systems_and_seeds"] = all(set(E[s][sd]) == set(orig + new) for s in SYSTEMS for sd in SEEDS)
    A["manifest_unique_ids"] = len(set(orig + new)) == len(orig + new) == 528
    A["manifest_counts"] = dict(Counter(r["dataset"] for r in man["expanded"]["problems"]))
    rk = defaultdict(set)
    for (stage, s, sd, p), r in sel.items():
        rk[(stage, s)].add(r["run_key"])
    A["run_keys"] = {f"{a}/{b}": sorted(v) for (a, b), v in rk.items()}
    A["one_run_key_per_system_and_stage"] = all(len(v) == 1 for v in rk.values())
    A["model_backend"] = {k: v.get("backend") for k, v in L["appr"].items()}
    A["same_backend_both_stages"] = L["appr"]["8B"].get("backend") == L["appr"]["8C"].get("backend")
    A["calibration_hash_in_approval"] = {k: v.get("calibration_hash") for k, v in L["appr"].items()}
    # tokens
    over, mism, callmis, grant_viol, neg = [], [], [], [], []
    for k, r in sel.items():
        if r["tokens_out"] > BUDGET:
            over.append(k)
        if r["tokens_out"] != sum(h["tok"] for h in r["h"]):
            mism.append(k)
        if any(h["tok"] != sum(o for _, o, _, _ in h["keys"]) for h in r["h"]):
            callmis.append(k)
        if any(o > g for h in r["h"] for _, o, g, _ in h["keys"]):
            grant_viol.append(k)
    A["over_budget"] = len(over)
    A["episode_tokens_differ_from_sum_of_actions"] = len(mism)
    A["action_tokens_differ_from_sum_of_calls"] = len(callmis)
    A["calls_exceeding_their_grant"] = len(grant_viol)
    A["max_tokens_out"] = max(r["tokens_out"] for r in sel.values())
    # cross-seed sharing
    shared = {}
    for stage in ("8B", "8C"):
        ks = {sd: set() for sd in SEEDS}
        for (st, s, sd, p), r in sel.items():
            if st == stage:
                for h in r["h"]:
                    ks[sd] |= {k for k, _, _, _ in h["keys"] if k}
        shared[stage] = {f"{a}&{b}": len(ks[a] & ks[b]) for i, a in enumerate(SEEDS) for b in SEEDS[i + 1:]}
    A["call_keys_shared_between_seeds"] = shared
    # shared first attempt (common random numbers): identical first-call key across systems
    diff_first, diff_verdict = 0, []
    for sd in SEEDS:
        for p in orig + new:
            first = {E[s][sd][p]["h"][0]["keys"][0][0] if E[s][sd][p]["h"][0]["keys"] else None for s in SYSTEMS}
            init = {s: E[s][sd][p]["initial_solved"] for s in SYSTEMS}
            diff_first += int(len(first) > 1)
            if len(set(init.values())) > 1:                  # same model output, different Lean verdict (e.g. a timeout)
                diff_verdict.append({"seed": sd, "problem_id": p, "first_attempt_solved": init,
                                     "reasons": {s: str(E[s][sd][p]["h"][0]["why"])[:80] for s in SYSTEMS},
                                     "finally_solved": {s: E[s][sd][p]["solved"] for s in SYSTEMS}})
    A["first_attempt_model_output_differs_between_systems"] = diff_first
    A["first_attempt_same_output_different_lean_verdict"] = diff_verdict
    # proof acceptance / statement integrity
    bad_final, unsolved_with_code, sorry_bad = [], 0, []
    for k, r in sel.items():
        if r["solved"]:
            fc = r["final_code"] or ""
            st = stmt[k[3]].rstrip()
            core = re.sub(r":=\s*by\s*$", "", st).rstrip()
            name = re.search(r"theorem\s+(\S+)", st).group(1)
            ok = core in fc and r["h"][-1]["ok"] and r["h"][-1]["why"] == "verified" and "atp_reference_statement" in fc
            if not ok:
                bad_final.append(k)
            body = fc.split(f"theorem {name}", 1)[1] if f"theorem {name}" in fc else ""
            if re.search(r"\bsorry\b|\badmit\b|\bnative_decide\b|^\s*axiom\s", body, re.M):
                sorry_bad.append(k)
        elif r["final_code"]:
            unsolved_with_code += 1
    A["solved_episodes"] = sum(r["solved"] for r in sel.values())
    A["solved_without_verbatim_statement_or_verified_last_step"] = len(bad_final)
    A["solved_with_sorry_admit_or_axiom_in_proof"] = len(sorry_bad)
    A["unsolved_with_final_code"] = unsolved_with_code
    A["solved_but_stop_not_solved"] = sum(r["solved"] and r["stop"] != "solved" for r in sel.values())
    A["stop_reasons"] = dict(Counter(r["stop"] for r in sel.values()))
    # accepted-proof files
    acc8c = json.loads(L["zc"].read("stage8c/analysis/new_accepted_proofs.json"))
    acc8b = json.loads(L["zb"].read("experiments/analysis/accepted_test_proofs.json"))
    s8c = {(x["system"], x["seed"], x["problem_id"]) for x in acc8c}
    e8c = {(s, sd, p) for (st, s, sd, p), r in sel.items() if st == "8C" and r["solved"]}
    A["accepted_proofs_8C"] = {"file": len(acc8c), "episodes_solved": len(e8c), "identical_sets": s8c == e8c,
                               "code_matches": sum(x["code"] == E[x["system"]][x["seed"]][x["problem_id"]]["final_code"] for x in acc8c)}
    s8b = {(x.get("system"), x.get("seed"), x.get("problem_id")) for x in acc8b}
    e8b = {(s, sd, p) for (st, s, sd, p), r in sel.items() if st == "8B" and r["solved"]}
    A["accepted_proofs_8B"] = {"file": len(acc8b), "episodes_solved": len(e8b), "identical_sets": s8b == e8b}
    # Stage 8B digest (the original 143 evaluation is preserved)
    ms = L["multiseed"]
    rows = {s: {sd: dict(v) for sd, v in L["full8b"][s].items()} for s in L["full8b"]}
    dig = "".join(ms.digest(rows, sd) for sd in SEEDS)
    A["stage8b_digest_matches_fingerprint_recorded_before_8C"] = dig == L["fp8b"]["digest"]
    A["verifier_infra_failures"] = {f"{k[0]}/{k[1]}/{k[2]}/{k[3]}": r["verifier_infra_failures"] for k, r in sel.items()
                                    if r["verifier_infra_failures"]}
    A["PASSED"] = (A["selected_episodes"] == A["expected_episodes"] and A["missing_cells"] == 0 and not misplaced
                   and A["one_run_key_per_system_and_stage"] and A["same_backend_both_stages"] and A["over_budget"] == 0
                   and A["episode_tokens_differ_from_sum_of_actions"] == 0 and A["calls_exceeding_their_grant"] == 0
                   and all(v == 0 for st in shared.values() for v in st.values()) and A["first_attempt_model_output_differs_between_systems"] == 0
                   and A["solved_without_verbatim_statement_or_verified_last_step"] == 0 and A["solved_with_sorry_admit_or_axiom_in_proof"] == 0
                   and A["accepted_proofs_8C"]["identical_sets"] and A["stage8b_digest_matches_fingerprint_recorded_before_8C"])
    return A


def imo_case(E, sel):
    out = {}
    for s in SYSTEMS:
        for sd in SEEDS:
            r = E[s][sd][IMO]
            steps = []
            for i, h in enumerate(r["h"]):
                steps.append({"t": i, "action": h["a"], "before": h["kb"], "after": h["ka"], "ok": h["ok"], "reason": str(h["why"])[:160],
                              "call_keys": [k for k, _, _, _ in h["keys"]], "tokens": h["tok"], "lean_s": h["lean_s"], "mode": h["mode"]})
            out[f"{s}/{sd}"] = {"solved": r["solved"], "infra": r["verifier_infra_failures"], "utc": r["utc"], "tokens": r["tokens_out"],
                                "steps": steps if r["verifier_infra_failures"] or (sd == 101 and s in ("M1", "M1_no_retrieve", "B3")) else len(steps)}
    return out


# ============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b8b", required=True)
    ap.add_argument("--b8c", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    L = load(args)
    sel, dups = select(L)
    E, misplaced = build_matrix(sel, L["man"])
    R = {"integrity": integrity(L, sel, dups, E, misplaced, L["man"])}
    print("integrity PASSED:", R["integrity"]["PASSED"])
    sets = sets_of(L["man"])
    R["sets"], cache = {}, {}
    for name, items in sets.items():
        R["sets"][name], S, T, ds, ids = analyse_set(E, items, None)
        cache[name] = (S, T, ds, ids)
        print(name, R["sets"][name]["comparisons"]["M1 - B3"]["difference"], R["sets"][name]["comparisons"]["M1 - B3"]["sign_flip_exact_p"])
    bench_ps = {b: R["sets"][f"benchmark:{b}"]["comparisons"]["M1 - B3"]["sign_flip_exact_p"] for b in BENCH}
    R["benchmark_holm_M1_vs_B3"] = {"raw_p": bench_ps, "holm": holm(bench_ps),
                                    "note": "secondary/exploratory family of the 4 distinct benchmarks (miniF2F = original 100 + new 127)"}
    # sensitivity without Imo1982P4
    R["sensitivity_without_Imo1982P4"] = {}
    for name in ("new_385", "combined_528", "benchmark:matholympiad"):
        items = [x for x in sets[name] if x[0] != IMO]
        r, *_ = analyse_set(E, items, None)
        R["sensitivity_without_Imo1982P4"][name] = {"n": r["n"], "comparisons": {k: {f: v[f] for f in ("difference", "difference_ci95",
                                                    "sign_flip_exact_p", "holm", "tokens_per_solved_ratio", "better_worse_equal")}
                                                    for k, v in r["comparisons"].items()}}
    R["Imo1982P4"] = imo_case(E, sel)
    # curves and matched comparisons
    R["curves"], R["matched"] = {}, {}
    for name in ("original_143", "new_385", "combined_528", "benchmark:proofnet", "benchmark:minif2f", "benchmark:matholympiad",
                 "benchmark:putnambench"):
        grid, cv, stok = cost_curves(E, sets[name])
        R["curves"][name] = {"grid": grid, "rates": cv}
        R["matched"][name] = matched(grid, cv)
        ids, ds = [p for p, _ in sets[name]], [d for _, d in sets[name]]
        boot = Boot(ds)
        R["matched"][name]["paired_difference_at_budget"] = {}
        for g in (4096, 8192, 16384, 24576, 32768):
            d = (stok["M1"] <= g).mean(1) - (stok["B3"] <= g).mean(1)
            R["matched"][name]["paired_difference_at_budget"][g] = {"difference": round(float(d.mean()), 5), "ci95": ci(boot.mean(d)),
                                                                     "sign_flip_p": round(p_sign_flip((stok["M1"] <= g).sum(1) - (stok["B3"] <= g).sum(1)), 5)}
    # physical tokens / wall clock
    orig = [p for p, _ in sets["original_143"]]
    new = [p for p, _ in sets["new_385"]]
    R["physical_tokens"] = {"original_143": physical_tokens(E, sets["original_143"], orig), "new_385": physical_tokens(E, sets["new_385"], new)}
    R["wall_clock_seconds_mean_per_episode"] = {s: round(float(np.mean([E[s][sd][p]["wall_seconds"] for sd in SEEDS for p in orig + new])), 1)
                                               for s in SYSTEMS}
    R["model_seconds_mean_per_episode"] = {s: round(float(np.mean([E[s][sd][p]["model_seconds"] for sd in SEEDS for p in orig + new])), 1)
                                          for s in SYSTEMS}
    R["cached_call_share"] = {s: round(sum(E[s][sd][p]["cached_calls"] for sd in SEEDS for p in orig + new) /
                                       max(1, sum(E[s][sd][p]["n_calls"] for sd in SEEDS for p in orig + new)), 4) for s in SYSTEMS}
    # actions
    tab, bycat, rows = actions(E, sets["combined_528"])
    R["actions"] = [{"system": s, "seed": sd, "benchmark": d, "action": a, **v, "success_rate": round(v["success"] / v["n"], 4)}
                    for (s, sd, d, a), v in sorted(tab.items(), key=lambda x: str(x[0]))]
    R["actions_by_category"] = [{"system": s, "benchmark": d, "action": a, "category_before": k, **v,
                                 "success_rate": round(v["success"] / v["n"], 4)} for (s, d, a, k), v in sorted(bycat.items(), key=lambda x: str(x[0]))]
    R["replan"], R["solved_by_action"] = replan_breakdown(E, sets["combined_528"])
    R["solved_by_action_proofnet"] = replan_breakdown(E, sets["benchmark:proofnet"])[1]
    R["retrieve"] = {}
    for s in ("M1",) + tuple(ABL):
        c = defaultdict(lambda: {"n": 0, "success": 0, "with_used_lemma": 0, "nothing_retrieved": 0})
        for sd in SEEDS:
            for p, d in sets["combined_528"]:
                for x in E[s][sd][p]["h"][1:]:
                    if x["a"] == "RETRIEVE":
                        for key in (x["mode"] or "none", f"{d}:{x['mode'] or 'none'}"):
                            c[key]["n"] += 1; c[key]["success"] += int(x["ok"]); c[key]["with_used_lemma"] += int(x["used"] > 0)
                            c[key]["nothing_retrieved"] += int(x["why"] == "nothing_retrieved")
        R["retrieve"][s] = dict(c)
    R["b3_decisions"] = {}
    for s in ("B3",):
        c = Counter()
        for sd in SEEDS:
            for p, d in sets["combined_528"]:
                for x in E[s][sd][p]["h"][1:]:
                    c[x["a"]] += 1
                    c["router_terminated_breakdown"] += int(x["terminated"])
        R["b3_decisions"][s] = dict(c)
    R["router"] = router_stats(E, sets["combined_528"])
    R["router_proofnet"] = router_stats(E, sets["benchmark:proofnet"], ("M1",))
    # ProofNet theorems that differ between M1 and B3
    S, T, ds, ids = cache["benchmark:proofnet"]
    diff = []
    for i, p in enumerate(ids):
        a, b = int(S["M1"][i].sum()), int(S["B3"][i].sum())
        if a != b:
            how = []
            for sd in SEEDS:
                r = E["M1"][sd][p]
                if r["solved"]:
                    last = r["h"][-1]
                    how.append(f"{sd}:{last['a']}" + (f"({last['mode']})" if last["a"] == "RETRIEVE" else "")
                               + f"@step{len(r['h']) - 1}")
            diff.append({"problem_id": p, "M1_solved_seeds": a, "B3_solved_seeds": b, "B1": int(S["B1"][i].sum()),
                         "B2": int(S["B2"][i].sum()), "M1_solving_steps": how,
                         "ablations": {x: int(S[x][i].sum()) for x in ABL}})
    R["proofnet_differing_theorems"] = diff
    # first-error categories after the shared first attempt, by benchmark
    cat = defaultdict(Counter)
    for sd in SEEDS:
        for p, d in sets["combined_528"]:
            r = E["M1"][sd][p]
            if not r["initial_solved"]:
                cat[d][r["h"][0]["ka"] or "-"] += 1
    R["first_attempt_error_categories"] = {k: dict(v) for k, v in cat.items()}
    R["calibration"] = {k: L["cal"][k] for k in ("counts", "p_marginal", "mean_tokens", "b3_lambda", "b3_training_rows",
                                                 "n_attempt_pools", "n_breakdowns", "p_table", "b3_model")}
    with open(out / "results" / "stage9_results.json", "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=1, ensure_ascii=False, default=str)
    write_tables(R, out / "tables")
    print("written", out / "results" / "stage9_results.json")


def _csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_tables(R, d: Path):
    sysrows, comprows = [], []
    for name, st in R["sets"].items():
        for s, v in st["systems"].items():
            sysrows.append({"set": name, "n_theorems": st["n"], "system": s, **{k: (json.dumps(x) if isinstance(x, (list, dict)) else x)
                                                                               for k, x in v.items()}})
        for c, v in st["comparisons"].items():
            comprows.append({"set": name, "comparison": c, "kind": v["kind"], "n_theorems": v["theorems"],
                             "rate_a": v["solve_rate"][0], "rate_b": v["solve_rate"][1], "difference": v["difference"],
                             "ci_low": v["difference_ci95"][0], "ci_high": v["difference_ci95"][1],
                             "macro_difference": v.get("macro_difference"), "p_exact_sign_flip": v["sign_flip_exact_p"], "holm": v["holm"],
                             "better_worse_equal": "/".join(map(str, v["better_worse_equal"])),
                             "mean_tokens_a": v["mean_tokens"][0], "mean_tokens_b": v["mean_tokens"][1],
                             "token_diff": v["mean_token_difference"], "tokens_per_solved_a": v["tokens_per_solved"][0],
                             "tokens_per_solved_b": v["tokens_per_solved"][1], "tps_ratio": v["tokens_per_solved_ratio"],
                             "tps_ratio_ci_low": v["tokens_per_solved_ratio_ci95"][0], "tps_ratio_ci_high": v["tokens_per_solved_ratio_ci95"][1]})
    _csv(d / "T_systems_by_set.csv", sysrows)
    _csv(d / "T_comparisons_by_set.csv", comprows)
    seedrows = []
    for name in ("original_143", "new_385", "combined_528"):
        for c in ("M1 - B3",) + tuple(f"{x} - M1" for x in ABL):
            for sd, v in R["sets"][name]["comparisons"][c]["per_seed"].items():
                seedrows.append({"set": name, "comparison": c, "seed": sd, "solved_a": v["solved"][0], "solved_b": v["solved"][1],
                                 "difference": v["difference"], "only_a": v["only_a_only_b"][0], "only_b": v["only_a_only_b"][1],
                                 "mcnemar_exact_p": v["mcnemar_exact_p"], "tps_ratio": v["tokens_per_solved_ratio"]})
    _csv(d / "T_per_seed.csv", seedrows)
    _csv(d / "T_actions.csv", R["actions"])
    _csv(d / "T_actions_by_error_category.csv", R["actions_by_category"])
    _csv(d / "T_replan_outcomes.csv", [{"system": s, "outcome": k, "n": n} for s, v in R["replan"].items() for k, n in sorted(v.items())])
    _csv(d / "T_solved_by_final_action.csv", [{"system": s, "final_action": k, "n": n} for s, v in R["solved_by_action"].items() for k, n in sorted(v.items())])
    _csv(d / "T_router_eligibility.csv", [{"system": s, "action": a, **v} for s, x in R["router"].items() for a, v in x.items()])
    _csv(d / "T_proofnet_differing_theorems.csv", [{**x, "M1_solving_steps": "; ".join(x["M1_solving_steps"]),
                                                    "ablations": json.dumps(x["ablations"])} for x in R["proofnet_differing_theorems"]])
    _csv(d / "T_success_cost_curves.csv", [{"set": n, "budget": g, **{s: v["rates"][s][i] for s in SYSTEMS}}
                                           for n, v in R["curves"].items() for i, g in enumerate(v["grid"])])
    _csv(d / "T_benchmark_holm.csv", [{"benchmark": b, "p_exact": p, "holm": R["benchmark_holm_M1_vs_B3"]["holm"][b]}
                                      for b, p in R["benchmark_holm_M1_vs_B3"]["raw_p"].items()])


if __name__ == "__main__":
    main()
