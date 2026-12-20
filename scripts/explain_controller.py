#!/usr/bin/env python
"""Prints the M1 score decomposition after a failed first attempt (Lean category E2 or E6), using the frozen code
and calibration. Usage: python scripts/explain_controller.py [--category E2|E6] [--system M1|M1_no_cost|...]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import controller_example as C  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--category", default="E2", choices=sorted(C.FIRST_ATTEMPT))
    ap.add_argument("--system", default="M1", choices=["M1", "M1_no_cost", "M1_no_error_features", "M1_no_retrieve",
                                                       "M1_no_repair"])
    a = ap.parse_args()
    print(C.format_decision(C.explain_decision(a.category, a.system)))
