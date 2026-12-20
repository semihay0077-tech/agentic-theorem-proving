#!/usr/bin/env python
"""Mode A: CPU-only demonstration with SIMULATED Lean and model (see src/atp_repro/demo.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import controller_example, demo  # noqa: E402

if __name__ == "__main__":
    demo.main()
    print("\nWorked M1 decision with the frozen calibration (simulated first attempt, real scoring):\n")
    print(controller_example.format_decision(controller_example.explain_decision("E2")))
