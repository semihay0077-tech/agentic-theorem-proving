"""Mode B: recompute the published statistics from the saved episode records (CPU only, no model, no Lean).

Inputs (both in this repository):
  results/episodes/episodes.csv.gz            one row per (stage, system, seed, problem): 12,672 episodes
  benchmarks/manifests/evaluation_set_528.csv the 528 problems in the manifest order used by the Stage 9 analysis

The statistics are computed by the *unchanged* Stage 9 analysis module (`atp_repro.stage9.stage9_analysis`):
exact sign-flip tests, Holm corrections, McNemar tests and the theorem-clustered bootstrap with its fixed seed.
The result is compared field by field with the archived `results/summary/stage9_results.json`.

Analyses that need the full action histories (action mixes, router statistics, REPLAN outcomes, integrity audit) are
not recomputed here; they need the raw result bundles (see docs/reproducibility.md, "Full Stage 9 analysis").
"""
from __future__ import annotations

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from .stage9 import stage9_analysis as S9

ROOT = Path(__file__).resolve().parents[2]
EPISODES = ROOT / "results" / "episodes" / "episodes.csv.gz"
MANIFEST = ROOT / "benchmarks" / "manifests" / "evaluation_set_528.csv"
ARCHIVED = ROOT / "results" / "summary" / "stage9_results.json"

HEADLINE_SETS = ("original_143", "new_385", "combined_528", "benchmark:minif2f", "benchmark:putnambench",
                 "benchmark:proofnet", "benchmark:matholympiad", "new:minif2f", "original:minif2f")


def load_manifest(path: Path = MANIFEST) -> dict:
    """Returns the Stage 9 manifest structure {"original_143": {"problems": [...]}, "new_problems": {...}}."""
    man = {"original_143": {"problems": []}, "new_problems": {"problems": []}}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            key = "original_143" if r["set"] == "original_143" else "new_problems"
            man[key]["problems"].append({"problem_id": r["problem_id"], "dataset": r["dataset"]})
    return man


def load_episodes(path: Path = EPISODES) -> dict:
    """E[system][seed][problem_id] = {"solved", "tokens_out", "initial_solved", ...} (the Stage 9 episode matrix)."""
    E: dict = defaultdict(lambda: defaultdict(dict))
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            E[r["system"]][int(r["seed"])][r["problem_id"]] = {
                "solved": r["solved"] == "True", "initial_solved": r["initial_solved"] == "True",
                "tokens_out": int(r["tokens_out"]), "tokens_in": int(r["tokens_in"]), "n_calls": int(r["n_calls"]),
                "stop": r["stop"], "dataset": r["dataset"], "stage": r["stage"], "run_key": r["run_key"]}
    return E


def recompute(sets: tuple[str, ...] = HEADLINE_SETS) -> dict:
    """Recomputes the per-set results, the benchmark-level Holm family and the anytime curves."""
    man, E = load_manifest(), load_episodes()
    all_sets = S9.sets_of(man)
    out = {"sets": {}, "curves": {}}
    for name in sets:
        out["sets"][name], *_ = S9.analyse_set(E, all_sets[name], None)
    bench_ps = {b: out["sets"][f"benchmark:{b}"]["comparisons"]["M1 - B3"]["sign_flip_exact_p"]
                for b in S9.BENCH if f"benchmark:{b}" in out["sets"]}
    if len(bench_ps) == len(S9.BENCH):
        out["benchmark_holm_M1_vs_B3"] = {"raw_p": bench_ps, "holm": S9.holm(bench_ps)}
    for name in ("original_143", "new_385", "combined_528", "benchmark:proofnet"):
        if name in sets:
            grid, cv, _ = S9.cost_curves(E, all_sets[name])
            out["curves"][name] = {"grid": grid, "rates": cv}
    return out


def _diff(a, b, path="", tol=1e-9, out=None):
    """Lists every field where the recomputed value differs from the archived one (JSON round trip of keys)."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(map(str, a)) | set(map(str, b)):
            va = a.get(k, a.get(int(k)) if k.lstrip("-").isdigit() else None) if isinstance(a, dict) else None
            vb = b.get(k)
            _diff(va, vb, f"{path}/{k}", tol, out)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", tol, out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (math.isclose(a, b, rel_tol=0, abs_tol=tol) or (math.isnan(a) and math.isnan(b))):
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


def verify(sets: tuple[str, ...] = HEADLINE_SETS, tol: float = 1e-9) -> dict:
    """Recomputes and compares with the archived Stage 9 results. Returns {"checked", "mismatches", "fields"}."""
    new = json.loads(json.dumps(recompute(sets)))           # same key types as the archived JSON
    old = json.loads(ARCHIVED.read_text(encoding="utf-8"))
    mism = []
    for name in sets:
        mism += _diff(new["sets"][name], old["sets"][name], f"sets/{name}", tol)
    if "benchmark_holm_M1_vs_B3" in new:
        for f in ("raw_p", "holm"):
            mism += _diff(new["benchmark_holm_M1_vs_B3"][f], old["benchmark_holm_M1_vs_B3"][f], f"benchmark_holm/{f}", tol)
    for name, cv in new["curves"].items():
        mism += _diff(cv, old["curves"][name], f"curves/{name}", tol)
    fields = sum(1 for _ in _leaves(new))
    return {"checked_sets": list(sets), "fields_compared": fields, "mismatches": mism, "recomputed": new}


def _leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from _leaves(v)
    else:
        yield x


def headline(results: dict | None = None) -> str:
    """A short human-readable summary of the main comparisons (from the recomputed or archived results)."""
    R = results or json.loads(ARCHIVED.read_text(encoding="utf-8"))
    lines = ["set            comparison   M1 rate  other   diff(pp)  95% CI (pp)        exact p   Holm"]
    for name in ("new_385", "original_143", "combined_528"):
        for comp in ("M1 - B3", "M1 - B1", "M1 - B2"):
            c = R["sets"][name]["comparisons"][comp]
            lo, hi = (round(100 * x, 2) + 0.0 for x in c["difference_ci95"])        # + 0.0 avoids printing -0.00
            holm = "" if c.get("holm") is None else f"{c['holm']:.3f}"
            lines.append(f"{name:<14} {comp:<11} {100 * c['solve_rate'][0]:6.2f}  {100 * c['solve_rate'][1]:6.2f}  "
                         f"{100 * c['difference']:+7.2f}   [{lo:+.2f}, {hi:+.2f}]   {c['sign_flip_exact_p']:.4f}   {holm}")
    hb = R.get("benchmark_holm_M1_vs_B3")
    if hb:
        lines.append("benchmark-level M1 - B3 (exploratory; Holm over 4 benchmarks): " +
                     ", ".join(f"{b} p={hb['raw_p'][b]:.5f} Holm={hb['holm'][b]:.4f}" for b in S9.BENCH))
    return "\n".join(lines)
