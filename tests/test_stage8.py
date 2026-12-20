"""Extra seeds: order, isolation, resume, statistics. SIMULATED Lean and model."""
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests import test_stage7
from tests.fakes import BAD, OK, SKETCH, kind, lemma_answer
from tests.test_stage7 import quiet

from atp.experiment import analysis as A
from atp.experiment import integration as it
from atp.experiment import multiseed as M
from atp.experiment import runner as R
from atp.experiment import stage7, stage8


class TestStatistics(unittest.TestCase):
    def test_sign_flip_is_exact(self):
        for d in ([1, 1, -1, 2, 0, 3], [1] * 6, [0, 0], [-2, 1, 1]):
            all_ = [abs(sum(s * x for s, x in zip(f, d))) for f in itertools.product((1, -1), repeat=len(d))]
            self.assertAlmostEqual(M.sign_flip(d), sum(v >= abs(sum(d)) for v in all_) / len(all_))
        self.assertAlmostEqual(M.sign_flip([1] * 3 + [-1]), A.mcnemar(3, 1))            # one seed: the exact McNemar test

    def test_clusters_are_not_independent_observations(self):
        def rec(s):
            return {"solved": s, "tokens_out": 100, "initial_solved": False}
        ids = [str(i) for i in range(100)]
        x = {p: rec(int(p) < 40) for p in ids}, {p: rec(int(p) < 30) for p in ids}
        S = dict.fromkeys(ids, "x")
        one = M.compare({1: x[0]}, {1: x[1]}, [1], ids, S)
        rep = M.compare(*({s: y for s in (1, 2, 3)} for y in x), [1, 2, 3], ids, S)     # three identical copies add no information
        self.assertEqual(one["solve_rate_difference_ci95"], rep["solve_rate_difference_ci95"])
        self.assertEqual(one["sign_flip_exact_p"], rep["sign_flip_exact_p"])
        self.assertEqual(rep["after_failed_first_attempt"]["solved"], [120, 90])
        self.assertEqual(M.holm({"a": .01, "b": .04, "c": .03}), {"a": .03, "c": .06, "b": .06})

    def test_strata_keep_their_size(self):
        W = M.weights(["a"] * 7 + ["b"] * 3)
        self.assertTrue(np.all(W[:, :7].sum(1) == 7) and np.all(W[:, 7:].sum(1) == 3))


class TestSeeds(unittest.TestCase):
    def lab(self, root):
        x = test_stage7.TestSequence.lab(self, root, "NVIDIA A100-SXM4-40GB")
        rule = x.gen.backend.rule
        x.gen.backend.rule = lambda m, s: rule(m, s) if kind(m) in ("SKETCH", "LEMMA") else f"seed {s}\n" + (OK if s % 4 == 0 else BAD)
        return x

    def test_schedule_resume_and_isolation(self):
        root, said = tempfile.mkdtemp(), []
        with mock.patch.object(A, "BOOT", 100), mock.patch.object(M, "BOOT", 200), \
                mock.patch.object(stage7, "projection", lambda lab: {"main_and_ablation_hours_upper": 1}):
            l1 = self.lab(root)
            with self.assertRaises(R.pl.StepError):                                     # seed 101 is missing
                stage8.run(l1.ws, l1, quiet)
            ok = {n: {"ok": True, "package": it.code_tag(n), "context": None} for n in it.LEAN_CHECKS}
            R.atomic_write_json(l1.root / "integration" / "integration_report.json", {"checks": ok})
            stage7.run(l1.ws, l1, printer=quiet)
            before = {p: p.read_bytes() for m in ("main", "ablation") for p in (l1.root / m / "episodes").glob("part-*")}
            original = (Path(root) / "final_results_bundle.zip").read_bytes()
            # interrupted in the second block, then continued in a new session
            l2, seen = self.lab(root), []
            real = l2.episode

            def episode(u, *a, **k):
                seen.append(u)
                if len(seen) == 300:
                    raise KeyboardInterrupt
                return real(u, *a, **k)
            l2.episode = episode
            with self.assertRaises(KeyboardInterrupt):
                stage8.run(l2.ws, l2, quiet)
            self.assertEqual({u.seed for u in seen}, {202, 303})
            l3 = self.lab(root)
            old = {r.seed for r in l2.gen.backend.calls}
            out = stage8.run(l3.ws, l3, lambda *a: said.append(str(a[0])))
            again = [r for r in l3.gen.backend.calls if r.seed in old and not r.request_id.startswith("probe")]
            self.assertEqual(again, [], "calls finished before the interruption are not repeated")
            l4 = self.lab(root)
            stage8.run(l4.ws, l4, quiet)
            self.assertEqual(len(l4.gen.backend.calls), 0)                              # everything finished: not even the probe
        for p, b in before.items():
            self.assertEqual(p.read_bytes(), b)
        self.assertEqual((Path(root) / "final_results_bundle_seed101.zip").read_bytes(), original)
        heads = [x for x in said if x.startswith("\n[")]
        self.assertEqual([h.split("] ")[1].split(":")[0] for h in heads],
                         ["seed 202, main", "seed 303, main", "seed 202, ablation", "seed 303, ablation", "seed 202, ablation", "seed 303, ablation"])
        self.assertIn("| 0 of 240", heads[0])
        self.assertNotIn("| 240 of 240", heads[1])
        self.assertTrue(any("B1 60/60, B2 60/60" in x and "remaining 0" in x for x in said))
        q, c = out["completeness"], out["checks"]
        self.assertEqual((q["finished_episodes"], q["unfinished"]), (3 * 8 * 60, []))
        self.assertEqual(set(c["model_calls_shared_between_seeds"].values()), {0})
        self.assertEqual((c["over_budget"], c["episode_tokens_differ_from_sum_of_calls"], c["first_attempt_not_identical_in_all_systems_of_a_seed"]),
                         (0, 0, 0))
        self.assertEqual(out["comparisons"]["M1 - B3"]["all"]["seeds"], [101, 202, 303])
        self.assertEqual(out["sensitivity_new_seeds_only"]["seeds"], [202, 303])
        for f in ("tables/episodes.csv", "tables/comparisons.csv", "figures/paired_differences.png", "completeness.json", "multiseed_analysis.md"):
            self.assertTrue((l3.root / "analysis" / f).exists(), f)

    def test_probe_refuses_a_server_that_ignores_seeds(self):
        lab = self.lab(tempfile.mkdtemp())
        lab.gen.backend.rule = lambda m, s: "same"
        with self.assertRaises(R.pl.StepError):
            stage8.seed_probe(lab, quiet)


if __name__ == "__main__":
    unittest.main()
