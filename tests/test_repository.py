"""Repository-level checks added in Stage 11 (CPU only; no model, no Lean, no GPU).

They establish that the reorganised repository is scientifically equivalent to the code and records of the study:
  * every frozen research file is byte-identical to its original (SHA-256 manifest in provenance/);
  * the agent-code fingerprint, the calibration hash and all eight run keys recomputed from this repository equal the
    values stored in the approval record and in all 12,672 episode records;
  * the Stage 9 statistics recomputed from the saved episode table equal the archived results exactly;
  * the controller example decomposes the router's own scores correctly;
  * the command-line entry points load and print their plans.
Tests marked "SIMULATED" use the rule-based mock Lean and mock model of atp_repro.mock.
"""
import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

from tests.helpers import ROOT  # noqa: F401  (puts src/ on sys.path)

sys.path.insert(0, str(ROOT / "src"))

from atp.config import config_hash, deep_merge  # noqa: E402
from atp.experiment.runner import AGENT_CODE, load_agent_config  # noqa: E402
from atp.integrity import sha256_file  # noqa: E402
from atp.provenance import fingerprint  # noqa: E402

SYSTEMS = ["B1", "B2", "B3", "M1", "M1_no_cost", "M1_no_repair", "M1_no_retrieve", "M1_no_error_features"]


def episodes():
    with gzip.open(ROOT / "results" / "episodes" / "episodes.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class FrozenSource(unittest.TestCase):
    def test_frozen_files_unchanged(self):
        bad = []
        for line in (ROOT / "provenance" / "frozen_files.sha256").read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            h, path, _orig = line.split("  ")
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != h:
                bad.append(path)
        self.assertEqual(bad, [], "frozen research files were modified")

    def test_no_untracked_files_in_frozen_package(self):
        listed = {ln.split("  ")[1] for ln in (ROOT / "provenance" / "frozen_files.sha256").read_text(encoding="utf-8")
                  .splitlines() if ln and not ln.startswith("#")}
        present = {p.relative_to(ROOT).as_posix() for d in ("src/atp", "configs", "lean")
                   for p in (ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts}
        self.assertEqual(present - listed, set(), "new files inside the frozen package change its fingerprints")


class RunIdentity(unittest.TestCase):
    """The run key of every episode binds code, system configuration, verifier settings, calibration, backend, GPU
    class and splits. Recomputing it from this repository proves that these are the ones that produced the records."""

    @classmethod
    def setUpClass(cls):
        cls.appr = json.loads((ROOT / "results" / "summary" / "experiment_approval.json").read_text(encoding="utf-8"))
        cls.cal = json.loads((ROOT / "results" / "summary" / "calibration_frozen.json").read_text(encoding="utf-8"))
        import atp.pipeline as pl
        cls.code = fingerprint({f: sha256_file(Path(pl.__file__).parent / f) for f in AGENT_CODE})

    def test_code_fingerprint_matches_approval(self):
        self.assertEqual(self.code[:16], self.appr["code"])

    def test_calibration_hash_matches_approval(self):
        self.assertEqual(config_hash(self.cal), self.appr["calibration_hash"])
        self.assertEqual(self.appr["calibration_hash"], "7800e01c742c0081")

    def test_run_keys_of_all_episodes(self):
        cfg = load_agent_config()
        keys = {}
        for s in SYSTEMS:
            sc = {**deep_merge(cfg["common"], cfg["systems"][s].get("set", {})), "policy": cfg["systems"][s]["policy"]}
            cal = self.cal if sc["policy"] in ("M1", "B3") else None
            keys[s] = fingerprint({"code": self.code, "cfg": sc, "verifier": cfg["verifier"], "cal": cal,
                                   "backend": self.appr["backend"], "gpu": self.appr["gpu"],
                                   "splits": self.appr["splits"]})[:12]
        recorded = {}
        for r in episodes():
            recorded.setdefault(r["system"], set()).add(r["run_key"])
        self.assertEqual({s: {k} for s, k in keys.items()}, recorded)


class PublishedResults(unittest.TestCase):
    def test_episode_table_complete(self):
        rows = episodes()
        self.assertEqual(len(rows), 12672)
        cells = Counter((r["system"], r["seed"], r["problem_id"]) for r in rows)
        self.assertEqual(set(cells.values()), {1})
        man = list(csv.DictReader(open(ROOT / "benchmarks" / "manifests" / "evaluation_set_528.csv", encoding="utf-8")))
        self.assertEqual(len(man), 528)
        self.assertEqual(len({r["problem_id"] for r in man}), 528)
        self.assertEqual(Counter(r["set"] for r in man), {"original_143": 143, "new_385": 385})
        self.assertEqual(Counter(r["dataset"] for r in man),
                         {"minif2f": 227, "putnambench": 43, "proofnet": 170, "matholympiad": 88})
        ids = {r["problem_id"] for r in man}
        for s in SYSTEMS:
            for sd in ("101", "202", "303"):
                self.assertEqual({p for (x, y, p) in cells if x == s and y == sd}, ids)
        stage_of = {r["problem_id"]: r["stage"] for r in rows}
        self.assertTrue(all(stage_of[r["problem_id"]] == ("8B" if r["set"] == "original_143" else "8C") for r in man))

    def test_stage9_statistics_reproduced_exactly(self):
        from atp_repro import published as P
        r = P.verify()
        self.assertEqual(r["mismatches"], [])
        self.assertGreater(r["fields_compared"], 5000)
        c = r["recomputed"]["sets"]["new_385"]["comparisons"]["M1 - B3"]
        self.assertAlmostEqual(c["difference"], 0.01126)
        self.assertAlmostEqual(c["sign_flip_exact_p"], 0.09884)
        self.assertEqual(c["better_worse_equal"], [16, 9, 360])
        pn = r["recomputed"]["benchmark_holm_M1_vs_B3"]
        self.assertAlmostEqual(pn["holm"]["proofnet"], 0.00391, places=5)


class Controller(unittest.TestCase):
    """SIMULATED first attempt (mock Lean); real router, configuration and frozen calibration."""

    def test_decomposition_equals_router(self):
        from atp_repro import controller_example as C
        for cat in ("E2", "E6"):
            d = C.explain_decision(cat)
            self.assertEqual(d["eligible"], ["RETRY", "REPAIR", "RETRIEVE"])      # REPLAN needs two failed candidates
            for a, row in d["rows"].items():
                m = 1.0
                for _, v in row["modifiers"]:
                    m *= v
                self.assertAlmostEqual(row["p"] * m, d["router_scores"][a]["gain"], places=6)
                self.assertAlmostEqual(row["cost"], d["router_scores"][a]["cost"], places=1)
                # the router reports gain and cost rounded (6 and 1 decimals) but scores with the unrounded values
                self.assertLess(abs(row["gain"] / (row["cost"] + 1) / d["router_scores"][a]["score"] - 1), 1e-4)
            self.assertEqual(d["chosen"], "REPAIR")

    def test_ablation_switches(self):
        from atp_repro import controller_example as C
        no_cost = C.explain_decision("E2", "M1_no_cost")
        self.assertTrue(all(abs(r["score"] - r["gain"]) < 1e-6 for r in no_cost["router_scores"].values()))
        no_err = C.explain_decision("E2", "M1_no_error_features")
        self.assertTrue(all(r["p_source"].startswith("p_marginal") for r in no_err["rows"].values()))
        self.assertNotIn("REPAIR", C.explain_decision("E2", "M1_no_repair")["eligible"])
        self.assertNotIn("RETRIEVE", C.explain_decision("E2", "M1_no_retrieve")["eligible"])

    def test_demo_budget_and_outcomes(self):
        from atp_repro import demo
        res = {s: demo.run_system(s) for s in demo.SYSTEMS}
        for s, r in res.items():
            self.assertLessEqual(r["tokens_out"], 32768)
            self.assertEqual(r["tokens_out"], sum(x["tokens"] for x in r["steps"]), s)
            self.assertEqual(r["steps"][0]["action"], "RETRY")                    # shared first attempt
        self.assertTrue(res["M1"]["solved"])
        self.assertFalse(res["B1"]["solved"])
        self.assertFalse(res["M1_no_retrieve"]["solved"])


class EntryPoints(unittest.TestCase):
    def run_script(self, name, *args):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args], capture_output=True, text=True,
                              env=env, timeout=600)

    def test_help_and_dry_run(self):
        for f in sorted((ROOT / "scripts").glob("*.py")):
            r = self.run_script(f.name, "--help")
            self.assertEqual(r.returncode, 0, f"{f.name}: {r.stderr[-400:]}")
        for f in ("prepare_environment.py", "prepare_datasets.py", "build_retrieval_index.py", "freeze_benchmarks.py",
                  "run_pilot.py", "run_calibration.py", "run_main.py", "run_ablations.py", "run_multiseed.py",
                  "prepare_extension.py", "run_extension.py"):
            r = self.run_script(f, "--dry-run")
            self.assertEqual(r.returncode, 0, f"{f}: {r.stderr[-400:]}")
        r = self.run_script("check_integration.py", "--part", "lean", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stderr[-400:])

    def test_analyze_results_cli(self):
        r = self.run_script("analyze_results.py")
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertIn("0 mismatches", r.stdout)


if __name__ == "__main__":
    unittest.main()
