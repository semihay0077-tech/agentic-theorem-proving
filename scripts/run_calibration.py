#!/usr/bin/env python
"""Mode C, step 7 (A100): freeze the controller calibration from development data only and record the approval.

Calls atp.experiment.stage7.freeze: diagnosis of saved development traces, replay of the pilot with the final code
(saved model calls are reused), M1 probability/cost tables and B3 logistic model + lambda (atp.experiment.calibrate),
runtime projection, and the approval record bound to code, calibration, backend, GPU class and splits.
If an approval already exists, it is checked instead (the published calibration hash is 7800e01c742c0081).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import session  # noqa: E402

if __name__ == "__main__":
    ap = session.add_common_args(argparse.ArgumentParser(description=__doc__))
    a = ap.parse_args()
    if a.dry_run:
        session.plan("run_calibration", ["stage7.freeze: development diagnosis", "pilot replay from saved calls",
                                         "calibrate (M1 tables, B3 model and lambda)", "projection", "record_approval"])
        sys.exit(0)
    from atp.config import config_hash
    from atp.experiment import runner as R, stage7
    from atp.integrity import read_json
    ws = session.open_workspace(a.drive_root, a.local_root, preflight=True)
    _, _, lab = session.open_lab(ws)
    if R.approval_path(lab).exists():
        R.check_approval(lab, read_json(lab.root / "calibration_frozen.json"))
        print("Approved configuration found and unchanged.")
    else:
        stage7.freeze(lab, lab.hardware["profile"]["concurrency"], print)
    print("calibration hash:", config_hash(read_json(lab.root / "calibration_frozen.json")))
