"""Stage 8C: loaders, headers, duplicates, manifests, schedule, resume, seed isolation, statistics. SIMULATED Lean and model."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import test_stage7, test_stage8
from tests.fakes import G
from tests.test_stage7 import quiet

from atp.experiment import analysis as A
from atp.experiment import integration as it
from atp.experiment import multiseed as M
from atp.experiment import runner as R
from atp.experiment import stage7, stage8, stage8c
from atp.experiment import stage8c_data as D
from atp.experiment import stage8c_stats as S
from atp.lean.messages import LeanMessage, LeanResponse
from atp.lean.pool import BASE_HEADER, header_opens

PN = [{"name": "exercise_1", "split": "test", "header": "import Mathlib\n\nopen Complex Filter\nopen scoped BigOperators Topology\n\nopen scoped BigOperators Topology\n\n",
       "formal_statement": "theorem exercise_1 (x : ℝ) (h : 0 < x) :\n  0 < x ^ 2 :=", "informal_prefix": "/-- x -/"},
      {"name": "exercise_2", "split": "valid", "header": "import Mathlib\n\n", "formal_statement": "theorem exercise_2 : True :="},
      {"name": "exercise_3", "split": "test", "header": "import Mathlib\n\n", "formal_statement": "def exercise_3 : Type := ℕ"},
      {"name": "exercise_4", "split": "test", "header": "import Mathlib\n\nopen Set\ndef T := 1\n", "formal_statement": "theorem exercise_4 : T = 1 :="}]
H = "\nimport Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n"
MOB = [{"name": "Imo1959P1", "solved": True, "category": "number theory", "tags": [], "header": H, "split": "test", "lean4_code": "SECRET",
        "formal_statement": "theorem imo1959_p1 (n : ℕ) : Nat.gcd (21*n+4) (14*n+3) = 1 := by sorry"},
       {"name": "Usa2005P2", "solved": False, "category": "algebra", "tags": [], "header": H, "split": "test", "lean4_code": "SECRET",
        "formal_statement": "/- special open -/ open Set\n\n\ntheorem usa2005_p2 (x : ℝ) : x ^ 2 ≥ 0 := by sorry"},
       {"name": "Imo1993P5", "solved": True, "category": "algebra", "tags": [], "header": H, "split": "test", "lean4_code": "SECRET",
        "formal_statement": "abbrev Good : Prop := True\n\ntheorem imo1993_p5 : Good := by sorry"}]


def jsonl(rows):
    p = Path(tempfile.mkdtemp()) / "f.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return p


class TestLoaders(unittest.TestCase):
    def test_proofnet(self):
        got, ex = D.load_proofnet(jsonl(PN))
        self.assertEqual([r["problem_id"] for r in got], ["proofnet/exercise_1"])                   # test split only
        r = got[0]
        self.assertEqual(r["formal_statement"], PN[0]["formal_statement"] + " by")                   # only `by` is appended
        self.assertEqual(header_opens(r["header"]), "open Complex Filter\nopen scoped BigOperators Topology")
        self.assertTrue(r["header"].startswith(BASE_HEADER))
        self.assertEqual(set(ex), {"proofnet/exercise_3", "proofnet/exercise_4"})
        self.assertEqual(G.__class__(r["name"], r["header"], r["formal_statement"]).core, PN[0]["formal_statement"][:-3].rstrip())

    def test_matholympiad(self):
        got, ex = D.load_matholympiad(jsonl(MOB))
        self.assertEqual([r["name"] for r in got], ["imo1959_p1", "usa2005_p2"])
        self.assertEqual(list(ex), ["matholympiad/Imo1993P5"])
        self.assertEqual(header_opens(got[1]["header"]), "open BigOperators Real Nat Topology Rat\nopen Set")
        self.assertTrue(all(r["formal_statement"].endswith(":= by") for r in got))
        self.assertNotIn("SECRET", json.dumps(got) + json.dumps(ex))                                  # no proofs, no solved labels
        self.assertNotIn("solved", json.dumps(got))

    def test_duplicates_across_benchmarks(self):
        old = [{"problem_id": "minif2f/imo_1959_p1", "name": "imo_1959_p1", "formal_statement": "theorem imo_1959_p1 (k : ℕ) : k = k := by"},
               {"problem_id": "putnambench/p", "name": "p", "formal_statement": "theorem p (y : ℝ) (h : 0 < y) :\n  0 < y ^ 2 := by"}]
        got, _ = D.load_proofnet(jsonl(PN))
        mob, _ = D.load_matholympiad(jsonl(MOB))
        twin = dict(mob[1], problem_id="matholympiad/Zwin", formal_statement=mob[1]["formal_statement"].replace("usa2005_p2", "twin"), name="twin")
        ex = D.duplicate_rules(old, got + mob + [twin], 0.85)
        self.assertTrue(ex["proofnet/exercise_1"].startswith("exact_duplicate_of:putnambench/p"))     # binder names do not matter
        self.assertTrue(ex["matholympiad/Imo1959P1"].startswith("same_competition_problem_as:minif2f/imo_1959_p1"))
        self.assertTrue(ex["matholympiad/Zwin"].startswith("exact_duplicate_of:matholympiad/Usa2005P2"))  # first in priority order wins
        self.assertNotIn("matholympiad/Usa2005P2", ex)


class TestManifests(unittest.TestCase):
    def recs(self, n, ds="proofnet", cat="c"):
        return [{"problem_id": f"{ds}/p{i}", "dataset": ds, "name": f"p{i}", "statement_sha256": str(i), "header": "h", "category": cat,
                 "extra": {"competition_group": "imo" if i % 2 else "usamo"}} for i in range(n)]

    def test_selection_is_reproducible_and_ignores_outcomes(self):
        a = self.recs(130, "matholympiad")
        b = [dict(r, solved=bool(i % 3), extra=dict(r["extra"], published_success=0.5)) for i, r in enumerate(a)]
        self.assertEqual(D.select_matholympiad(a), D.select_matholympiad(b))
        self.assertEqual(len(D.select_matholympiad(a)), 100)
        self.assertEqual(D.select_matholympiad(list(reversed(a))), D.select_matholympiad(a))

    def test_frozen_manifest_is_never_overwritten(self):
        p = Path(tempfile.mkdtemp()) / "m.json"
        m1 = D.manifest("new_problems", self.recs(5))
        D.protect(p, m1)
        self.assertEqual(D.protect(p, D.manifest("new_problems", self.recs(5)))["fingerprint"], m1["fingerprint"])
        with self.assertRaises(D.DataError):
            D.protect(p, D.manifest("new_problems", self.recs(6)))
        with self.assertRaises(D.DataError):
            D.manifest("x", self.recs(2) + self.recs(1))

    def test_lean_audit_and_resume(self):
        seen = []

        def check(code, t, header):
            seen.append(code)
            if "bad" in code:
                return LeanResponse(env=1, messages=[LeanMessage("error", "unknown identifier 'n'")])
            if "slow" in code:
                return LeanResponse(timeout=True)
            return LeanResponse(env=1, messages=[LeanMessage("warning", "declaration uses 'sorry'")])
        recs = [dict(r, formal_statement=f"theorem p{i} : {w} := by") for i, (r, w) in enumerate(zip(self.recs(3), ("True", "bad", "slow")))]
        ck = Path(tempfile.mkdtemp()) / "a.jsonl"
        got = D.lean_audit(recs, check, ck, 1, quiet)
        self.assertEqual(list(got.values()), ["ELABORATES_WITH_PLACEHOLDER", "STATEMENT_ERROR", "TIMEOUT"])
        self.assertTrue(all(c.startswith("set_option autoImplicit false in\n") and c.endswith("\n  sorry") for c in seen))
        self.assertEqual(len(seen), 4)                                                              # one retry after the timeout
        D.lean_audit(recs, check, ck, 1, quiet)
        self.assertEqual(len(seen), 4)                                                              # resumed from the checkpoint


class TestRun(unittest.TestCase):
    def test_schedule_resume_isolation_and_completeness(self):
        root = tempfile.mkdtemp()
        lab = test_stage8.TestSeeds.lab(self, root)
        with mock.patch.object(A, "BOOT", 100), mock.patch.object(M, "BOOT", 200), \
                mock.patch.object(stage7, "projection", lambda lab: {"main_and_ablation_hours_upper": 1}):
            ok = {n: {"ok": True, "package": it.code_tag(n), "context": None} for n in it.LEAN_CHECKS}
            R.atomic_write_json(lab.root / "integration" / "integration_report.json", {"checks": ok})
            stage7.run(lab.ws, lab, printer=quiet)
            stage8.run(lab.ws, lab, quiet)
            before = {p: p.read_bytes() for p in Path(root, "experiments").rglob("part-*")}
            test = [dict(r, statement_sha256=r["problem_id"]) for r in lab.problems("test").values()]
            new = [dict(r, problem_id=f"{ds}/q{i}", dataset=ds) for ds, n in (("minif2f", 4), ("proofnet", 3), ("matholympiad", 3))
                   for i, r in enumerate(test[:n])]
            md = Path(root) / "stage8c" / "manifests"
            D.protect(md / "original_143.json", D.manifest("original_143", test))
            D.protect(md / "new_problems.json", D.manifest("new_problems", new))
            mock143 = mock.patch.object(D, "load_manifest", lambda ws, kind="new_problems": R.read_json(md / f"{kind}.json"))
            with mock143:
                l2, seen = test_stage8.TestSeeds.lab(self, root), []
                with mock.patch.object(stage8c, "lab8c", lambda ws, lab: self.wrap(ws, lab, seen)):
                    with self.assertRaises(KeyboardInterrupt):
                        stage8c.run(l2.ws, l2, quiet)
                    part = S.analyse(l2.ws, l2, self.plain(l2))
                    self.assertFalse(part["sets"]["new_problems"]["comparisons"].get("M1 - B3", {}).get("complete", False))
                    self.assertTrue(part["sets"]["original_143"]["comparisons"]["M1 - B3"]["complete"])
                l3, said = test_stage8.TestSeeds.lab(self, root), []
                out = stage8c.run(l3.ws, l3, lambda *a: said.append(str(a[0])))
                l4 = test_stage8.TestSeeds.lab(self, root)
                stage8c.run(l4.ws, l4, quiet)
                self.assertEqual(len(l4.gen.backend.calls), 0)                                      # nothing twice, not even the probe
        for p, b in before.items():
            self.assertEqual(p.read_bytes(), b, "Stage 8B files must not change")
        heads = [x.split(" | ")[:3] for x in said if x.startswith("\n[")]
        self.assertEqual([(h[0].split("] ")[1].split()[0], h[1], h[2]) for h in heads][:6],
                         [("main", "minif2f", "seed 101"), ("main", "minif2f", "seed 202"), ("main", "minif2f", "seed 303"),
                          ("main", "proofnet", "seed 101"), ("main", "proofnet", "seed 202"), ("main", "proofnet", "seed 303")])
        self.assertEqual(len(heads), 15)
        u = out["completeness"]["units"]
        self.assertTrue(all(x["complete"] for x in u))
        c = out["checks"]
        self.assertEqual((c["over_budget"], c["episode_tokens_differ_from_sum_of_calls"], c["duplicate_units"]), (0, 0, 0))
        self.assertEqual(set(c["new_calls_shared_between_seeds"].values()), {0})
        s = out["sets"]
        self.assertEqual((s["original_143"]["theorems"], s["new_problems"]["theorems"], s["combined"]["theorems"]), (60, 10, 70))
        self.assertTrue(s["combined"]["comparisons"]["M1 - B3"]["complete"])
        self.assertIn("macro", s["combined"]["comparisons"]["M1 - B3"])
        self.assertIn("benchmark:proofnet", s)
        self.assertTrue((Path(root) / "stage8c_results_bundle.zip").exists())
        self.assertTrue((Path(root) / "final_results_bundle.zip").exists())

    def plain(self, lab):
        x = R.Lab(lab.ws, lab.gen.backend, lab.verifier, lab.retriever, lab.hardware, root=D.root(lab.ws) / "experiments")
        x.problems = lab.problems
        return x

    def wrap(self, ws, lab, seen):
        x = self.plain(lab)
        real = x.episode

        def episode(u, *a, **k):
            seen.append(u)
            if len(seen) == 70:
                raise KeyboardInterrupt
            return real(u, *a, **k)
        x.episode = episode
        return x


class TestOffline(unittest.TestCase):
    def test_macro_and_power(self):
        rows = {s: {sd: {} for sd in S.SEEDS} for s in ("M1", "B3")}
        strata = {}
        for i in range(40):
            ds = "a" if i < 30 else "b"
            strata[str(i)] = ds
            for sd in S.SEEDS:
                rows["M1"][sd][str(i)] = {"solved": i < 12 or (ds == "b" and i < 35), "tokens_out": 1, "initial_solved": False}
                rows["B3"][sd][str(i)] = {"solved": i < 10, "tokens_out": 1, "initial_solved": False}
        m = S.macro(rows, "M1", "B3", S.SEEDS, list(strata), strata)
        self.assertAlmostEqual(m["per_benchmark"]["a"], 2 / 30, 4)
        self.assertAlmostEqual(m["per_benchmark"]["b"], 5 / 10, 4)
        self.assertAlmostEqual(m["difference"], (2 / 30 + .5) / 2, 4)


if __name__ == "__main__":
    unittest.main()


class TestBuild(unittest.TestCase):
    """The complete CPU preparation with mocked Stage 2 inputs and a mocked Lean check."""

    def ws(self, root):
        class Cfg(dict):
            drive_root = Path(root)
        cfg = Cfg(leakage={"near_duplicate_jaccard": 0.85}, lean={"statement_timeout_s": 5})
        art = Path(root) / "artifacts"
        return type("W", (), {"cfg": cfg, "artifacts": type("A", (), {"path": staticmethod(lambda n: art / n)})})()

    def stage2(self):
        from atp.datasets.loaders import Problem
        out = []
        for i in range(30):
            name = f"mathd_algebra_{i}"
            st = f"theorem {name} (x : ℝ) (h : x = {i}) : x + {i} = {2 * i} := by"
            out.append(Problem(f"minif2f/{name}", "minif2f", name, "minif2f_deepseek", "test" if i < 20 else "valid", HDR, "record", st,
                               D.sha256_bytes(st.encode()), "mathd_algebra"))
        return out

    def test_build(self):
        root = tempfile.mkdtemp()
        ws, probs = self.ws(root), self.stage2()
        test_pool = [p.problem_id for p in probs if p.source_split == "test" and p.problem_id != "minif2f/mathd_algebra_3"]
        from atp.datasets import splits
        frozen = {"test": splits.stratified_select([(p, "mathd_algebra") for p in test_pool], 8, "salt"), "salt": "salt",
                  "excluded": {"minif2f/mathd_algebra_3": "approved_review"}, "pool_sizes": {"minif2f": {"test": len(test_pool)}},
                  "fingerprint": "f"}
        R.atomic_write_json(Path(root) / "artifacts" / "splits_frozen" / "split_manifest.json", frozen)
        raw = Path(root) / "stage8c" / "raw"
        raw.mkdir(parents=True)
        (raw / "proofnet.jsonl").write_bytes(jsonl(PN).read_bytes())
        (raw / "MOBench.jsonl").write_bytes(jsonl(MOB).read_bytes())
        by = {p.problem_id: p for p in probs}
        orig = [by[p].to_dict() for p in frozen["test"]]

        def check(code, t, header):
            return LeanResponse(env=1, messages=[LeanMessage("warning", "declaration uses 'sorry'")])
        with mock.patch.object(D, "acquire", lambda raw, fetch=None: {k: {"sha256": "x" * 64, "revision": "r", "url": "u"} for k in D.SOURCES}), \
                mock.patch.object(D.pl, "load_problems", lambda ws: probs), \
                mock.patch.object(D.pl, "_rule_based_exclusions", lambda ws, e, p: ({x.problem_id for x in p}, {}, [])), \
                mock.patch("atp.stage2_final.load_split", lambda ws, part: orig):
            with self.assertRaises(D.DataError):                         # the original manifest must have 143 problems
                D.build(ws, check, quiet, decls=["Nat.add_comm"])
            self.assertFalse((Path(root) / "stage8c" / "manifests" / "new_problems.json").exists())
            n143 = [dict(r, problem_id=f"{r['problem_id']}#{k}") for k in range(18) for r in orig][:143]
            with mock.patch("atp.stage2_final.load_split", lambda ws, part: n143):
                rep = D.build(ws, check, quiet, decls=["Nat.add_comm", "Foo.imo1959_p1"])
                again = D.build(ws, None, quiet)
        new = D.load_manifest(ws)
        self.assertEqual(rep["counts"]["new"], {"minif2f": 11, "proofnet": 1, "matholympiad": 1})
        self.assertEqual(rep["minif2f_check"]["frozen_test_reproduced"], True)
        self.assertNotIn("minif2f/mathd_algebra_3", {r["problem_id"] for r in new["problems"]})       # Stage 2 exclusion kept
        self.assertFalse({r["problem_id"] for r in new["problems"]} & set(frozen["test"]))
        self.assertEqual(rep["excluded"]["matholympiad/Imo1959P1"].split(":")[0], "benchmark_identifier_in_environment")
        self.assertEqual(again, rep)
        self.assertEqual(D.load_manifest(ws, "expanded")["counts"], {"minif2f": 143 + 11, "proofnet": 1, "matholympiad": 1})


HDR = "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n"


# Hotfix 1: the real failure. ProofNet names are textbook exercise numbers, so different books share them (DeepSeek-Prover-V1.5
# proofnet.jsonl, test split: exercise_3_4 x2, exercise_1_4 x2, exercise_4_5_23 x2, exercise_5_1 x3, all with different statements).
PN_SHARED = [{"name": "exercise_5_1", "split": "test", "header": "import Mathlib\n\nopen Complex\n", "formal_statement": "theorem exercise_5_1 (z : ℂ) : z = z :="},
             {"name": "exercise_5_1", "split": "test", "header": "import Mathlib\n\nopen Real\n", "formal_statement": "theorem exercise_5_1 (x : ℝ) (h : 0 < x) : 0 < x ^ 3 :="},
             {"name": "exercise_5_1", "split": "test", "header": "import Mathlib\n\nopen Module\n", "formal_statement": "theorem exercise_5_1 (n : ℕ) : n + 0 = n :="},
             {"name": "exercise_5_1", "split": "valid", "header": "import Mathlib\n\n", "formal_statement": "theorem exercise_5_1 : True :="},
             {"name": "exercise_3_4", "split": "test", "header": "import Mathlib\n\nopen Real\n", "formal_statement": "theorem exercise_3_4 (a : ℤ) : a * 1 = a :="},
             {"name": "exercise_3_4", "split": "test", "header": "import Mathlib\n\nopen Real\n", "formal_statement": "theorem exercise_3_4 (a : ℤ) : a * 1 = a :="},
             {"name": "exercise_9", "split": "test", "header": "import Mathlib\n\n", "formal_statement": "theorem exercise_9 (q : ℚ) : q - q = 0 :="}]


class TestHotfix1(unittest.TestCase):
    def ok(self, code, t, header):
        self.calls.append(code)
        if "x ^ 3" in code:                                     # one of the three exercise_5_1 records fails
            return LeanResponse(env=1, messages=[LeanMessage("error", "unknown identifier")])
        return LeanResponse(env=1, messages=[LeanMessage("warning", "declaration uses 'sorry'")])

    def setUp(self):
        self.calls = []

    def test_shared_names_get_collision_free_ids_and_keep_provenance(self):
        got, ex = D.load_proofnet(jsonl(PN_SHARED))
        ids = [r["problem_id"] for r in got]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(got), 5)                           # 3 x exercise_5_1, 1 x exercise_3_4 (the repeat is excluded), exercise_9
        self.assertIn("proofnet/exercise_9", ids)               # unshared names keep their id
        shared = [r for r in got if r["name"] == "exercise_5_1"]
        self.assertEqual(len(shared), 3)
        for r in shared:
            self.assertRegex(r["problem_id"], r"^proofnet/exercise_5_1__[0-9a-f]{8}$")
            self.assertEqual(r["extra"]["source_id"], "exercise_5_1")
            self.assertTrue(r["formal_statement"].startswith("theorem exercise_5_1 "))   # statement (and theorem name) untouched
        self.assertEqual([v.split(":")[0] for v in ex.values()], ["repeated_source_record_of"])
        D.manifest("new_problems", got)                         # the failing call on Colab
        with self.assertRaises(D.DataError):                    # what the old ids gave
            D.manifest("new_problems", [dict(r, problem_id="proofnet/" + r["name"]) for r in got])
        again, _ = D.load_proofnet(jsonl(list(reversed(PN_SHARED))))
        self.assertEqual(sorted(ids), sorted(r["problem_id"] for r in again))   # ids do not depend on record order

    def test_audit_cache_under_old_ids_is_reused_and_failures_are_not_masked(self):
        got, _ = D.load_proofnet(jsonl(PN_SHARED))
        ck = Path(tempfile.mkdtemp()) / "a.jsonl"
        old = [dict(r, problem_id="proofnet/" + r["name"]) for r in got]
        first = {}                                               # the old audit: its result dict collapsed the three records
        for r in old:
            first.update(D.lean_audit([r], self.ok, ck, 1, quiet))
        self.assertEqual(len(first), 3)                          # 5 records, 3 outcomes: the masking seen on Colab (289 vs 284)
        n = len(self.calls)
        new = D.lean_audit(got, self.ok, ck, 1, quiet)
        self.assertEqual(len(self.calls), n)                     # nothing is re-run: same statement and header hashes
        self.assertEqual(len(new), 5)
        bad = [k for k, v in new.items() if v != "ELABORATES_WITH_PLACEHOLDER"]
        self.assertEqual(len(bad), 1)
        self.assertTrue(bad[0].startswith("proofnet/exercise_5_1__"))
        with self.assertRaises(D.DataError):
            D.lean_audit(old, self.ok, ck, 1, quiet)

    def test_record_is_not_its_own_duplicate_but_twins_are(self):
        got, _ = D.load_proofnet(jsonl(PN_SHARED))
        twin = dict(got[0], problem_id="proofnet/zz", name="zz", formal_statement=got[0]["formal_statement"].replace("exercise_5_1", "zz"))
        ex = D.duplicate_rules(got, got + [twin], 0.85)
        self.assertEqual(list(ex), ["proofnet/zz"])
        self.assertTrue(ex["proofnet/zz"].startswith("exact_duplicate_of:"))

    def test_validation_blocks_freezing(self):
        got, _ = D.load_proofnet(jsonl(PN_SHARED))
        audit = D.lean_audit(got, self.ok, Path(tempfile.mkdtemp()) / "a.jsonl", 1, quiet)
        good = [r for r in got if audit[r["problem_id"]] == "ELABORATES_WITH_PLACEHOLDER"]
        orig = [{"problem_id": "minif2f/o", "dataset": "minif2f", "formal_statement": "theorem o : 1 = 1 := by"}]
        fr = {"dev": ["minif2f/d"], "pilot": ["proofnet/exercise_9"]}
        self.assertTrue(D.validate(orig, good, orig, {"dev": [], "pilot": []}, audit, D.PRIORITY)["every_new_benchmark_problem_passed_lean_audit"])
        for args in ((orig, got, orig, {}, audit),                                  # one record failed the audit
                     (orig, good + good[:1], orig, {}, audit),                      # duplicate id
                     (orig, good, orig, fr, audit),                                 # pilot problem
                     (orig + good[:1], good, orig, {}, audit),                      # in the original 143
                     (orig, good, orig + [dict(good[0], problem_id="minif2f/x")], {}, audit)):   # same statement as a Stage 2 problem
            with self.assertRaises(D.DataError):
                D.validate(*args, D.PRIORITY)
