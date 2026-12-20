#!/usr/bin/env python
"""Mode C, step 1 (Stage 2, CPU runtime): environment check, pinned Lean E1 toolchain + Mathlib build, Lean smoke test.

Runs atp.pipeline.step_environment / step_lean_setup / step_lean_smoke through the resumable status tracker, exactly
as notebook 01 did. The Mathlib build is long (hours) and is checkpointed to the persistent folder; run again to resume.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import session  # noqa: E402

if __name__ == "__main__":
    ap = session.add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--build-chunk-hours", type=float, default=3.0, help="max hours per build run before a checkpoint")
    a = ap.parse_args()
    if a.dry_run:
        session.plan("prepare_environment", ["step_environment", "step_lean_setup (E1)", "step_lean_smoke (E1)"])
        sys.exit(0)
    from atp import pipeline
    ws = session.open_workspace(a.drive_root, a.local_root)
    S = ws.status
    S.run("environment", lambda: pipeline.step_environment(ws))
    S.run("lean_setup", lambda: pipeline.step_lean_setup(ws, "E1", build_chunk_seconds=a.build_chunk_hours * 3600),
          requires=("environment",))
    S.run("lean_smoke", lambda: pipeline.step_lean_smoke(ws, "E1"), requires=("lean_setup",))
    print("Stage 2 status:", S.overall())
