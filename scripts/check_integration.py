#!/usr/bin/env python
"""Mode C, step 5 (Stages 3-5): real Lean checks (soundness, statement tampering, recovery, headers, decomposition,
retrieval) on a CPU runtime, then real model checks (generation, batching, all four actions, strict budget, sharing,
resume) on a GPU runtime. The pilot and all test runs refuse to start until these checks have passed.

Usage: python scripts/check_integration.py --part lean     (CPU)
       python scripts/check_integration.py --part gpu      (A100)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import session  # noqa: E402

if __name__ == "__main__":
    ap = session.add_common_args(argparse.ArgumentParser(description=__doc__,
                                                         formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--part", choices=["lean", "gpu"], required=True)
    a = ap.parse_args()
    if a.dry_run:
        session.plan("check_integration", ["integration.lean_suite" if a.part == "lean" else "integration.gpu_suite"])
        sys.exit(0)
    from atp.experiment import integration as it, report
    ws = session.open_workspace(a.drive_root, a.local_root, preflight=True)
    verifier, retriever, lab = session.open_lab(ws, need_gpu=a.part == "gpu")
    suite = it.Suite(ws.cfg.drive_root / "experiments")
    ok = it.lean_suite(ws, verifier, retriever, suite) if a.part == "lean" else it.gpu_suite(lab, suite)
    for k, v in suite.rep["checks"].items():
        print("PASS" if v["ok"] else "FAIL", k)
    print(report.make_bundle(ws.cfg.drive_root / "experiments", ws.cfg.drive_root, "stage3_5_results_bundle"))
    sys.exit(0 if ok else 1)
