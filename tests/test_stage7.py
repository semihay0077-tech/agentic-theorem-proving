"""Approved scope, closing claims, analysis and resume with SIMULATED Lean and model."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import test_t4
from tests.fakes import G, OK, fake_compile, verifier
from tests.helpers import HEADER
from tests.test_decomposition_check import Pool

from atp.agent import decompose as D
from atp.experiment import analysis as A
from atp.experiment import integration as it
from atp.experiment import runner as R
from atp.experiment import stage7
from atp.lean.verify import Verifier


def quiet(*_a, **_k):
    pass


class TestClosingClaim(unittest.TestCase):
    def why(self, body, flag=True):
        try:
            return len(D.build(G, OK.replace("good_tactic", body), verifier(), "1", flag).targets)
        except D.SketchError as exc:
            return str(exc)

    def test_rule(self):
        final = "have h₁ : x = 1 := by sorry\n  have h : x + 1 = 2 := by sorry\n  exact h"
        self.assertEqual(self.why(final), 2)
        self.assertEqual(self.why(final, False), "circular_claim")                       # behaviour of the first pilot
        self.assertEqual(self.why("have h : x + 1 = 2 := by sorry\n  exact h"), "circular_claim")
        first = "have h : x + 1 = 2 := by sorry\n  have h₁ : x = 1 := by sorry\n  exact h"
        self.assertEqual(self.why(first), "circular_claim")                              # the goal before the other claim
        twice = "have h₁ : x = 1 := by sorry\n  have a : x + 1 = 2 := by sorry\n  have h : x + 1 = 2 := by sorry\n  exact h"
        self.assertEqual(self.why(twice), "circular_claim")

    def test_real_check_covers_it(self):
        r = it.decomposition_check(Verifier(Pool(ambiguous=True), ".", compile_file=fake_compile), HEADER)
        self.assertTrue(r["ok"], r["error"])
        self.assertEqual(len(r["final"]["lemmas"]), 3)


class TestStatistics(unittest.TestCase):
    def test_tests(self):
        self.assertEqual(A.mcnemar(0, 0), 1.0)
        self.assertAlmostEqual(A.mcnemar(0, 6), 0.03125)
        self.assertAlmostEqual(A.mcnemar(3, 5), 0.7265625)
        lo, hi = A.wilson(50, 100)
        self.assertAlmostEqual(lo, .4038, 3)
        self.assertAlmostEqual(hi, .5962, 3)
        ci = A.bootstrap([(1, 0)] * 30 + [(0, 0)] * 70, ["a"] * 100, lambda q: sum(x[0] - x[1] for x in q) / len(q))
        self.assertTrue(.19 < ci[0] < .23 and .37 < ci[1] < .41, ci)

    def test_prefix_budget(self):
        h = [{"detail": {"calls": [{"out": 3000}]}}, {"detail": {"calls": [{"out": 500}]}}]
        r = {"solved": True, "tokens_out": 3500, "history": h}
        self.assertEqual([A.solved_at(r, b) for b in (3400, 3600, 4096)], [False, False, True])     # 600 left: no call may start

    def test_names(self):
        self.assertEqual(A._named(["Real.exp_bound'", "Nat.foo", "Set.bar"], "apply exp_bound' ; bar ; Nat.foobar"), ["Real.exp_bound'"])


class TestSequence(unittest.TestCase):
    def lab(self, root, gpu):
        lab = test_t4.TestT4Pilot.lab(self, root, gpu, "bf16")
        lab.ws.reports_dir, lab.ws.cfg.drive_root = Path(root) / "reports", Path(root)
        return lab

    def test_full_run_is_resumable(self):
        root, said = tempfile.mkdtemp(), []
        lab = self.lab(root, "NVIDIA A100-SXM4-40GB")
        ok = {n: {"ok": True, "package": it.code_tag(n), "context": None} for n in it.LEAN_CHECKS}
        R.atomic_write_json(lab.root / "integration" / "integration_report.json", {"checks": ok})

        def hours(h):
            return mock.patch.object(stage7, "projection", lambda lab: {"main_and_ablation_hours_upper": h})
        with hours(99), self.assertRaises(R.pl.StepError):
            stage7.run(lab.ws, lab, printer=quiet)
        self.assertFalse((lab.root / "main").exists())
        with hours(1), mock.patch.object(A, "BOOT", 200):
            out = stage7.run(lab.ws, lab, printer=lambda *a: said.append(str(a[0])))
            rep = out["seeds"]["101"]
            self.assertEqual(len(rep["systems"]), 8)
            self.assertEqual(rep["comparisons"]["M1 - B3"]["kind"], "primary")
            self.assertEqual(rep["comparisons"]["M1 - B3"]["all"]["problems"], 60)
            self.assertTrue((Path(root) / "final_results_bundle.zip").exists())
            lab2 = self.lab(root, "NVIDIA A100-SXM4-80GB")                     # a new session; the larger A100 is the same class
            again = stage7.run(lab2.ws, lab2, printer=quiet)
            self.assertEqual(len(lab2.gen.backend.calls), 0, "nothing may be generated twice")
            self.assertEqual(again["seeds"]["101"]["systems"], rep["systems"])
            ext = stage7.run(lab2.ws, lab2, [202], quiet)
            self.assertEqual(list(ext["seeds"]), ["101", "202"])
        cal = R.read_json(lab.root / "calibration_frozen.json")
        self.assertEqual(cal, R.read_json(lab.root / "pilot" / "calibration_stage1.json")["calibration"])
        with self.assertRaises(R.NotApproved):
            R.run_test_mode(lab, "main", 1, seeds=[7])
        R.atomic_write_json(lab.root / "calibration_frozen.json", {**cal, "b3_lambda": 1})
        with self.assertRaises(R.NotApproved):                                # changed after the approval
            R.run_test_mode(lab, "main", 1)


if __name__ == "__main__":
    unittest.main()
