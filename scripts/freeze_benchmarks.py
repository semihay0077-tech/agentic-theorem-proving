#!/usr/bin/env python
"""Mode C, step 4 (Stage 2 finalisation, CPU): atp.stage2_final.finalize, as run in the study (notebook 02, Section 2):
carry over finished Stage 2 steps, supplementary statement audit (recovered PutnamBench headers), provisional splits
again, the recorded review decisions (configs/review_decisions.json), freezing of the dev/pilot/test splits, CPU tests.

The study's frozen split fingerprint begins with 03ac89af0b4fef1a; benchmarks/splits/ documents it. A different
fingerprint means a different benchmark selection and must not be used to reproduce the published results.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atp_repro import session  # noqa: E402

EXPECTED_PREFIX = "03ac89af0b4fef1a"

if __name__ == "__main__":
    ap = session.add_common_args(argparse.ArgumentParser(description=__doc__))
    a = ap.parse_args()
    if a.dry_run:
        session.plan("freeze_benchmarks", ["stage2_final.finalize (E1): supplementary audit, review decisions, freeze"])
        sys.exit(0)
    from atp import stage2_final
    ws = session.open_workspace(a.drive_root, a.local_root)
    frozen = stage2_final.finalize(ws, "E1")
    fp = str((frozen or {}).get("fingerprint", ""))
    print("Frozen split fingerprint:", fp[:16], "(study:", EXPECTED_PREFIX + ")")
