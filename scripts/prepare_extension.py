#!/usr/bin/env python
"""Mode C (Stage 8C preparation, CPU): the 385-problem extension, added AFTER Stage 8B was complete and frozen.

Pins and checks the ProofNet and MathOlympiadBench sources (revision + SHA-256), applies the eligibility rules R0-R6,
audits every candidate statement in Lean E1 (statements only), selects the MathOlympiadBench subset deterministically
and freezes the manifests (atp.experiment.stage8c_data.build). A second run only prints the frozen result.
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
        session.plan("prepare_extension", ["stage8c_data.build (sources, rules, Lean statement audit, selection)",
                                           "freeze manifests new_problems / expanded"])
        sys.exit(0)
    from atp import pipeline as pl
    from atp.experiment import integration as it, stage8c_data as D8
    from atp.retrieval import leakage as lk
    ws = session.open_workspace(a.drive_root, a.local_root)
    if not (D8.root(ws) / "manifests" / "new_problems.json").exists():
        verifier = it.setup_lean(ws)
        mods = (ws.artifacts.path(pl.decls_name(ws, "E1")) / "modules.txt").read_text(encoding="utf-8").split()
        D8.build(ws, verifier.pool.check, print, decls=D8.environment_names(ws),
                 scan=lambda names: lk.scan_imported_sources(ws.mathlib_dir("E1"), names, mods))
    man = D8.load_manifest(ws)
    print("FROZEN new problems:", man["counts"], "| fingerprint", man["fingerprint"][:16], "(study: bce60d0a50c71a0c)")
