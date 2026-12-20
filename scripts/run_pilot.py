#!/usr/bin/env python
"""Mode C, step 6 (Stage 6, A100): the pilot on the 40 DEVELOPMENT problems (never test problems): B1, B2 and the
random-action EXPLORE system, whose episodes provide the calibration data for M1 and the attempt pools for B3.

Usage: python scripts/run_pilot.py     (resumable: finished episodes are kept, saved model calls are reused)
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
        session.plan("run_pilot", ["integration.require_integration", "runner.run_pilot (development problems)",
                                   "report.pilot_report", "report.make_bundle -> pilot_results_bundle.zip"])
        sys.exit(0)
    from atp.experiment import integration as it, report, runner
    ws = session.open_workspace(a.drive_root, a.local_root, preflight=True)
    _, _, lab = session.open_lab(ws)
    it.require_integration(lab.root)
    with report.GpuMonitor() as mon:
        pilot = runner.run_pilot(lab, lab.hardware["profile"]["concurrency"])
    rep = report.pilot_report(lab, pilot, {**lab.hardware, "peak_memory_mib": mon.peak})
    print(report.to_markdown(rep))
    print(report.make_bundle(lab.root, ws.cfg.drive_root, "pilot_results_bundle", [ws.reports_dir / "splits_frozen.json"]))
