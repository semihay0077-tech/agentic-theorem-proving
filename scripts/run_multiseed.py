#!/usr/bin/env python
"""Mode C (Stage 8B, A100): seeds 202 and 303 for all eight systems on the original 143 problems, unchanged
configuration (atp.experiment.stage8.run: seed probe, resumable scheduler, multi-seed analysis). Requires the Stage 7
results and approval in the same persistent folder."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import session  # noqa: E402

if __name__ == "__main__":
    ap = session.add_common_args(argparse.ArgumentParser(description=__doc__))
    a = ap.parse_args()
    if a.dry_run:
        session.plan("run_multiseed (stage8.run)", ["seed probe", "seeds 202 and 303, 8 systems", "multi-seed analysis"])
        sys.exit(0)
    from atp.experiment import stage8
    session.require_a100("Stage 8B")
    ws = session.open_workspace(a.drive_root, a.local_root, preflight=True)
    _, _, lab = session.open_lab(ws)
    stage8.run(ws, lab)
