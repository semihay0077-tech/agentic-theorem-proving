#!/usr/bin/env python
"""Mode B: reproduce the published statistics from saved records (CPU only).

Default (seconds): recompute the per-set comparisons, Holm families and anytime curves from
results/episodes/episodes.csv.gz with the unchanged Stage 9 statistics and compare them field by field with
results/summary/stage9_results.json.

--full: rerun the complete Stage 9 analysis (integrity audit, action and router statistics, all tables) from the two
original result bundles of the reproducibility archive (about 5-10 minutes, about 1.5 GB RAM).
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="run the full Stage 9 analysis on the result bundles")
    ap.add_argument("--b8b", help="final_results_bundle.zip (Stages 7-8B) from the reproducibility archive")
    ap.add_argument("--b8c", help="stage8c_results_bundle.zip (Stage 8C) from the reproducibility archive")
    ap.add_argument("--out", default=str(ROOT / "build" / "stage9"), help="output folder for --full")
    a = ap.parse_args()
    if a.full:
        if not (a.b8b and a.b8c):
            ap.error("--full needs --b8b and --b8c (see docs/reproducibility.md)")
        script = ROOT / "src" / "atp_repro" / "stage9" / "stage9_analysis.py"
        sys.exit(subprocess.call([sys.executable, str(script), "--b8b", a.b8b, "--b8c", a.b8c, "--repo", str(ROOT),
                                  "--out", a.out]))
    from atp_repro import published as P
    r = P.verify()
    print(P.headline(r["recomputed"]))
    print(f"\nCompared {r['fields_compared']} recomputed values with results/summary/stage9_results.json: "
          f"{len(r['mismatches'])} mismatches.")
    for m in r["mismatches"][:20]:
        print("  MISMATCH", m)
    sys.exit(1 if r["mismatches"] else 0)
