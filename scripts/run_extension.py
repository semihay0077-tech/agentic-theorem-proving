#!/usr/bin/env python
"""Mode C (Stage 8C, A100): all eight systems x seeds 101/202/303 on the 385 new problems, with the code, configuration,
calibration and run keys of Stage 8B unchanged (atp.experiment.stage8c.run; resumable, fixed block order)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import session  # noqa: E402

if __name__ == "__main__":
    ap = session.add_common_args(argparse.ArgumentParser(description=__doc__))
    a = ap.parse_args()
    if a.dry_run:
        session.plan("run_extension (stage8c.run)", ["load frozen manifest", "protect Stage 8B records",
                                                     "main + ablation blocks, seeds 101/202/303", "Stage 8C analysis"])
        sys.exit(0)
    from atp.experiment import stage8c as C8, stage8c_data as D8
    session.require_a100("Stage 8C")
    ws = session.open_workspace(a.drive_root, a.local_root, preflight=True)
    D8.load_manifest(ws)                                  # refuses before any GPU work if prepare_extension.py was not run
    _, _, lab = session.open_lab(ws)
    C8.run(ws, lab)
