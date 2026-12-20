#!/usr/bin/env python
"""Regenerates the manuscript figures (PDF, SVG, PNG) with the unchanged Stage 9 figure script.

Default input: results/summary/stage9_results.json (or a stage9_results.json written by analyze_results.py --full).
Usage: python scripts/generate_figures.py [--results PATH] [--out build/figures]"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(ROOT / "results" / "summary" / "stage9_results.json"))
    ap.add_argument("--out", default=str(ROOT / "build" / "figures"))
    a = ap.parse_args()
    from atp_repro.stage9 import stage9_figures as F
    with tempfile.TemporaryDirectory() as base:
        (Path(base) / "results").mkdir()
        shutil.copyfile(a.results, Path(base) / "results" / "stage9_results.json")
        sys.argv = ["stage9_figures.py", "--out", base]
        F.main()
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for f in (Path(base) / "figures").iterdir():
            shutil.copyfile(f, out / f.name)
    print("figures written to", out)
