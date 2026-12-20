#!/usr/bin/env python
"""Mode C, step 2 (Stage 2, CPU): download the pinned benchmark sources, parse and compare, audit every statement in
Lean E1, remove duplicates and build the provisional development/test splits (miniF2F, PutnamBench).

Same steps and order as notebook 01: acquire -> parse_compare -> audit -> duplicates -> provisional_splits.
The splits are frozen later by scripts/freeze_benchmarks.py (after the retrieval index and the leakage checks).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import session  # noqa: E402

if __name__ == "__main__":
    ap = session.add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--no-numina-comparison", action="store_true", help="skip the AI-MO/minif2f_test comparison")
    a = ap.parse_args()
    if a.dry_run:
        session.plan("prepare_datasets", ["step_acquire", "step_parse_and_compare", "step_audit (E1)", "step_duplicates",
                                          "step_provisional_splits (E1)"])
        sys.exit(0)
    from atp import pipeline
    ws = session.open_workspace(a.drive_root, a.local_root)
    S = ws.status
    S.run("acquire", lambda: pipeline.step_acquire(ws), requires=("environment",))
    S.run("parse_compare", lambda: pipeline.step_parse_and_compare(ws, with_numina=not a.no_numina_comparison),
          requires=("acquire",))
    S.run("audit", lambda: pipeline.step_audit(ws, "E1"), requires=("lean_smoke", "parse_compare"))
    S.run("duplicates", lambda: pipeline.step_duplicates(ws), requires=("parse_compare",))
    S.run("provisional_splits", lambda: pipeline.step_provisional_splits(ws, "E1"), requires=("audit", "duplicates"))
    print("Stage 2 status:", S.overall())
