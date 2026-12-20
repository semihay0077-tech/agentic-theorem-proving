#!/usr/bin/env python
"""Mode C, step 8 (Stage 7, A100): the original 143-problem test set, in the frozen order of the study:
remaining Lean check -> (calibration/approval if missing) -> MAIN (B1, B2, B3, M1; seed 101) -> ablations -> optional
extension seeds. This is atp.experiment.stage7.run, the code that produced the Stage 7 results. Resumable.

Usage: python scripts/run_main.py [--extra-seeds 202 303]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import session  # noqa: E402

if __name__ == "__main__":
    ap = session.add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--extra-seeds", type=int, nargs="*", default=None, help="pre-specified extension seeds (202, 303)")
    a = ap.parse_args()
    if a.dry_run:
        session.plan("run_main (stage7.run)", ["Lean decomposition check", "freeze or check approval",
                                               "main: B1 B2 B3 M1, seed 101", "ablation: M1_no_cost",
                                               "ablation: M1_no_repair M1_no_retrieve M1_no_error_features",
                                               f"extension seeds: {a.extra_seeds or 'none'}"])
        sys.exit(0)
    from atp.experiment import stage7
    ws = session.open_workspace(a.drive_root, a.local_root, preflight=True)
    _, _, lab = session.open_lab(ws)
    stage7.run(ws, lab, a.extra_seeds)
