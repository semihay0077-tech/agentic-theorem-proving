"""CPU tests of calibration, storage, sharing, resume and locking with SIMULATED Lean and model (tests/fakes.py)."""
import random
import tempfile
import unittest
from pathlib import Path

from tests.fakes import BAD, G, OK, SKETCH, FakeModel, cfg, kind, lemma_answer, retriever, verifier
from tests.helpers import HEADER

from atp.agent import policies as P
from atp.agent.features import attempt_features, normalize_proof, ratio
from atp.config import load_yaml
from atp.experiment import calibrate as C
from atp.experiment import runner as R
from atp.experiment.store import CachedGenerator, PartStore
from atp.model.backends import BackendError, choose_profile
from atp.model.interfaces import GenerationRequest, SamplingConfig


def quiet(*_a):
    pass


class TestSearch(unittest.TestCase):
    def test_fast_search_is_identical(self):
        from atp.agent.search import FastBM25
        from atp.retrieval.bm25 import BM25Index
        rng = random.Random(3)
        words = [f"w{i}" for i in range(30)]
        idx = BM25Index.build((f"d{i}", rng.choices(words, k=rng.randint(1, 12))) for i in range(400))
        fast = FastBM25(idx)
        for _ in range(60):
            q, ex = rng.choices(words + ["zz"], k=rng.randint(1, 9)), {f"d{rng.randrange(400)}" for _ in range(rng.randint(0, 9))}
            self.assertEqual(fast.search(q, 5, ex), idx.search(q, 5, ex))
        self.assertEqual(fast.search(["zz"], 5), [])


class TestCalibration(unittest.TestCase):
    def test_features(self):
        def naive(a, b):
            t = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
            for i, x in enumerate(a):
                for j, y in enumerate(b):
                    t[i + 1][j + 1] = t[i][j] + 1 if x == y else max(t[i][j + 1], t[i + 1][j])
            return 2 * t[-1][-1] / (len(a) + len(b))
        rng = random.Random(0)
        for _ in range(50):
            a, b = ("".join(rng.choice("abcd") for _ in range(rng.randint(1, 70))) for _ in range(2))
            self.assertAlmostEqual(ratio(a, b), naive(a, b))
        self.assertEqual(normalize_proof(":= by\n  have foo : 1 = 1 := rfl\n  exact foo"),
                         normalize_proof(":= by\n  have bar : 1 = 1 := rfl\n  exact bar"))
        self.assertEqual(attempt_features([None], [[]]), [1.0, 0.0, 1.0])
        self.assertEqual(attempt_features([None, None], [["a", "a"], ["a", "b"]])[1:], [0.5, 0.5])

    def test_logistic_matches_sklearn(self):
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rng = random.Random(1)
        X = [[rng.random(), rng.random() * 3, 1 / rng.randint(1, 8)] for _ in range(200)]
        y = [int(rng.random() < 0.2 + 0.5 * x[0]) for x in X]
        m, sc = C.fit_logistic(X, y), StandardScaler().fit(X)
        lr = LogisticRegression(C=1.0, max_iter=1000, tol=1e-9).fit(sc.transform(X), y)
        for x in X[:20]:
            self.assertAlmostEqual(P.logistic(m, x), lr.predict_proba(sc.transform([x]))[0, 1], places=4)
        self.assertEqual(C.fit_logistic([[1, 2, 3]], [0])["type"], "constant")

    def test_lambda_prefers_the_better_option(self):
        bad = [{"problem": "p", "tokens": 1000, "ok": False, "code": ":= by\n  a", "errors": ["e"]} for _ in range(4)]
        model = {"type": "constant", "value": 0.05}
        r = C.select_lambda(model, [bad], [{"problem": "p", "tokens": 1000, "ok": True}], 8000, 2, 4)
        self.assertGreater(r["lambda"], 5e-5)
        ok = [dict(a, ok=i == 3) for i, a in enumerate(bad)]
        r = C.select_lambda(model, [ok], [{"problem": "p", "tokens": 4000, "ok": False}], 8000, 2, 4)
        self.assertLessEqual(r["lambda"], 5e-5)


class TestStore(unittest.TestCase):
    def test_part_store_survives_damage(self):
        root = Path(tempfile.mkdtemp())
        s = PartStore(root, 1e9)
        s.add({"a": "é⊢"}); s.flush(); s.add({"a": 2}); s.flush()
        (root / "part-9.jsonl.gz").write_bytes(b"torn")
        (root / "tmp-part-8.jsonl.gz").write_bytes(b"half")
        self.assertEqual(PartStore(root).read(), [{"a": "é⊢"}, {"a": 2}])

    def test_cache_is_exact(self):
        root, sc = tempfile.mkdtemp(), SamplingConfig(1.0, 0.95)
        g = CachedGenerator(FakeModel(lambda m, s: "x" * 100), root)

        def req(n, seed=1):
            return [GenerationRequest("r", (("user", "q"),), n, seed, sc)]
        self.assertEqual(g.generate(req(200))[0].generated_tokens, 100)
        self.assertTrue(g.generate(req(150))[0].meta["cached"])                    # ended by itself within the limit
        self.assertEqual(g.generate(req(50))[0].finish_reason, "length")           # shorter limit: generated separately
        self.assertFalse(g.generate(req(200, 2))[0].meta.get("cached"))
        g.store.flush()
        g2 = CachedGenerator(FakeModel(lambda m, s: "y"), root)
        self.assertEqual(g2.generate(req(200))[0].text, "x" * 100)


class TestRunner(unittest.TestCase):
    RECS = {f"d/p{i}": {"problem_id": f"d/p{i}", "name": "demo_thm", "header": HEADER, "formal_statement": G.statement,
                        "dataset": "d", "category": "c"} for i in range(6)}

    def lab(self, rule, root):
        class Cfg:
            drive_root = Path(root)

        class Art:
            def path(self, n):
                return Path(root) / n

        class WS:
            cfg, artifacts, review_dir = Cfg(), Art(), Path(root) / "review"
        c = R.load_agent_config()
        c["common"] = cfg()
        return R.Lab(WS(), FakeModel(rule), verifier(), retriever(), {"name": "FakeGPU"}, c, flush_seconds=0.05)

    @staticmethod
    def rule(m, s):
        k = kind(m)
        return SKETCH if k == "SKETCH" else lemma_answer(m, "bad_tactic") if k == "LEMMA" else BAD.replace("bad_tactic", f"bad_t{s}")

    def test_sharing_interruption_and_resume(self):
        # distinct seeds per problem would need distinct names; here problems share calls on purpose (stress for the cache)
        units = R.units_for(self.RECS, ["B1", "B2", "M1", "B3"], [1], 4000)
        full = self.lab(self.rule, tempfile.mkdtemp())
        self.assertTrue(full.run("pilot", units, self.RECS, C.PRIOR, 8, progress=quiet)["complete"])
        self.assertEqual(len({r["history"][0]["detail"]["calls"][0]["key"] for r in full.results("pilot")}), 1)
        calls = full.gen.backend.calls
        self.assertEqual(len({(c.messages, c.seed, c.max_new_tokens) for c in calls}), len(calls))

        root = tempfile.mkdtemp()
        lab = self.lab(self.rule, root)
        lab.gen.backend.fail_after = 9                                             # crash in the middle of an episode
        with self.assertRaises(KeyboardInterrupt):
            lab.run("pilot", units, self.RECS, C.PRIOR, 3, progress=quiet)
        paid = lab.gen.new_tokens
        self.assertGreater(paid, 0)
        lab2 = self.lab(self.rule, root)
        self.assertTrue(lab2.run("pilot", units, self.RECS, C.PRIOR, 8, progress=quiet)["complete"])
        self.assertEqual(paid + lab2.gen.new_tokens, full.gen.new_tokens)          # nothing generated twice

        def trace(lab_):
            return {(r["problem_id"], r["system"]): (r["tokens_out"], [h["action"] for h in r["history"]])
                    for r in lab_.results("pilot")}
        self.assertEqual(trace(full), trace(lab2))                                 # identical trajectories after the crash
        n = len(lab2.gen.backend.calls)
        self.assertEqual(lab2.run("pilot", units, self.RECS, C.PRIOR, 8, progress=quiet)["run_now"], 0)
        self.assertEqual(len(lab2.gen.backend.calls), n)

    def test_infrastructure_failure_is_not_unsolved(self):
        def rule(m, s):
            raise RuntimeError("boom")
        lab = self.lab(rule, tempfile.mkdtemp())
        self.assertFalse(lab.run("pilot", [R.Unit("d/p1", "B1", 1, 1000)], self.RECS, C.PRIOR, 1, progress=quiet)["complete"])
        self.assertEqual(lab.results("pilot")[0]["status"], "FAILED_INFRA")

    def test_full_pilot_report_and_lock(self):
        from atp.experiment import report
        root = tempfile.mkdtemp()
        lab = self.lab(lambda m, s: OK if s % 4 == 0 else self.rule(m, s), root)
        test = {f"t/{i}": dict(self.RECS["d/p0"], problem_id=f"t/{i}", dataset=("minif2f", "putnambench")[i % 2]) for i in range(8)}
        recs = {p: dict(r, name="demo_thm", dataset="minif2f") for p, r in self.RECS.items()}
        lab.problems = lambda part: recs if part == "pilot" else test
        exp = {"budget": 4000, "seeds": [1], "pool_attempts": 4}
        out = R.run_pilot(lab, 6, exp, progress=quiet)
        self.assertTrue(out["complete"])
        n = len(lab.gen.backend.calls)
        self.assertEqual(R.run_pilot(lab, 6, exp, progress=quiet)["calibration"], out["calibration"])
        self.assertEqual(len(lab.gen.backend.calls), n)                            # a repeated pilot costs nothing
        orig = report.load_experiment
        report.load_experiment = lambda m: exp if m == "pilot" else orig(m)
        try:
            rep = report.pilot_report(lab, out)
        finally:
            report.load_experiment = orig
        self.assertEqual(set(rep["systems"]), {"B1", "B2", "B3", "M1", "EXPLORE"})
        self.assertEqual(rep["projection"]["preferred"]["main"]["episodes"], 8 * 3 * 4)
        for mode in ("main", "ablation"):                                          # still locked after the pilot
            with self.assertRaises(R.NotApproved):
                R.run_test_mode(lab, mode, 1)
        with self.assertRaises(R.NotApproved):
            R.record_approval(lab, "preferred", "yes")
        R.record_approval(lab, "deadline_safe", "I approve the deadline_safe scope after evaluating the pilot")
        cal = R.read_json(lab.root / "calibration_frozen.json")
        self.assertEqual(R.check_approval(lab, cal)["main"]["seeds"], [101])
        with self.assertRaises(R.NotApproved):                                     # changed calibration -> approval void
            R.check_approval(lab, dict(cal, b3_lambda=0.123))

    def test_run_key_depends_on_what_matters(self):
        lab = self.lab(self.rule, tempfile.mkdtemp())
        cal2 = dict(C.PRIOR, b3_lambda=0.5)
        self.assertEqual(lab.run_key("B1", C.PRIOR), lab.run_key("B1", cal2))
        self.assertNotEqual(lab.run_key("B3", C.PRIOR), lab.run_key("B3", cal2))
        keys = {lab.run_key(s, C.PRIOR) for s in lab.cfg["systems"]}
        self.assertEqual(len(keys), len(lab.cfg["systems"]))                   # every system/ablation is distinct
        lab.hardware = {"name": "Other"}
        self.assertNotIn(lab.run_key("B1", C.PRIOR), keys)


class TestConfigs(unittest.TestCase):
    def test_experiment_files(self):
        sysn = set(R.load_agent_config()["systems"])
        for scope in ("preferred", "deadline_safe"):
            s = R.final_scope(scope)
            self.assertEqual(s["main"]["systems"], ["B1", "B2", "B3", "M1"])
            self.assertIn("M1_no_cost", s["ablation"]["systems"])
            self.assertTrue(set(s["ablation"]["systems"]) <= sysn and len(s["ablation"]["systems"]) == 4)
        self.assertNotIn("test_problems", R.load_experiment("pilot"))

    def test_gpu_profiles(self):
        def gpu(n, gb):
            return {"name": n, "memory_total_mib": gb * 1024}
        self.assertEqual(choose_profile(gpu("NVIDIA A100-SXM4-40GB", 40))["precision"], "bf16")
        self.assertEqual(choose_profile(gpu("NVIDIA L4", 22.5))["precision"], "fp8")
        t4 = choose_profile(gpu("Tesla T4", 15))
        self.assertEqual((t4["backend"], t4["precision"], t4["dtype"], t4["fallback"]["backend"]), ("vllm", "nf4", "float16", "hf"))
        with self.assertRaises(BackendError):
            choose_profile(None)

    def test_stage2_decisions_file(self):
        root = Path(R.REPO_ROOT)
        dec = R.read_json(root / "configs" / "review_decisions.json")
        self.assertEqual(len(dec["items"]), 19)
        self.assertEqual(sorted(k for k, v in dec["items"].items() if v["decision"] == "keep"),
                         ["P1:minif2f/amc12a_2021_p18", "P1:minif2f/amc12b_2002_p4"])
        self.assertEqual(len(R.read_json(root / "configs" / "putnam_headers.json")["overrides"]), 7)
        self.assertTrue(load_yaml(root / "configs" / "agent.yaml"))


if __name__ == "__main__":
    unittest.main()
