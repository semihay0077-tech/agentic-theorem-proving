#!/usr/bin/env python
"""Mode C, step 3 (Stage 2, CPU): extract all Mathlib declarations of Lean E1, build the BM25 index and run the
leakage checks (benchmark names in the environment and in imported sources).

Same steps as notebook 01: extract -> index -> leakage. The exact `exact?` probe (L5) stays optional, as in the study.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import session  # noqa: E402

if __name__ == "__main__":
    ap = session.add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--exact-probe", action="store_true", help="optional slow Lean `exact?` leakage probe (off in the study)")
    a = ap.parse_args()
    if a.dry_run:
        session.plan("build_retrieval_index", ["step_extract (E1)", "step_index (E1)", "step_leakage (E1)"])
        sys.exit(0)
    from atp import pipeline
    ws = session.open_workspace(a.drive_root, a.local_root)
    S = ws.status
    S.run("extract", lambda: pipeline.step_extract(ws, "E1"), requires=("lean_smoke",))
    S.run("index", lambda: pipeline.step_index(ws, "E1"), requires=("extract", "parse_compare"))
    S.run("leakage", lambda: pipeline.step_leakage(ws, "E1", exact_probe=a.exact_probe), requires=("index",))
    print("Stage 2 status:", S.overall())
