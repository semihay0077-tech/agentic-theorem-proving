#!/usr/bin/env python
"""Mode C (A100): run or resume ONLY the approved ablation blocks of the original 143-problem test set.

run_main.py already runs the ablations in the study's order; this entry point exists to resume or inspect them
separately. It uses atp.experiment.runner.run_test_mode, the same function as the study, which refuses to run without
the frozen calibration and a matching approval, and accepts only approved systems and pre-specified seeds.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import session  # noqa: E402

ABLATIONS = ["M1_no_cost", "M1_no_repair", "M1_no_retrieve", "M1_no_error_features"]

if __name__ == "__main__":
    ap = session.add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--systems", nargs="*", default=ABLATIONS, choices=ABLATIONS)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="extension seeds only (202, 303); default 101")
    a = ap.parse_args()
    if a.dry_run:
        session.plan("run_ablations", [f"runner.run_test_mode(ablation, systems={a.systems}, seeds={a.seeds or [101]})"])
        sys.exit(0)
    from atp.experiment import runner as R
    ws = session.open_workspace(a.drive_root, a.local_root, preflight=True)
    _, _, lab = session.open_lab(ws)
    for _ in range(2):                         # the second pass repeats infrastructure failures only (as in the study)
        r = R.run_test_mode(lab, "ablation", lab.hardware["profile"]["concurrency"], None, print, a.systems, a.seeds)
        if not r["failed_infra"]:
            break
    print({k: r[k] for k in ("complete", "failed_infra") if k in r})
