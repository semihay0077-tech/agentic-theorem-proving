"""CPU dry run of the Rev1 dataset/retrieval pipeline on SYNTHETIC data with a MOCK Lean REPL and a FAKE
declarations artifact (no Lean, no network):
parse -> compare -> duplicates -> mock audit -> provisional splits -> (fake) extraction artifact -> real BM25
index -> real leakage checks -> review (pending) -> decisions -> freeze -> idempotent recheck; plus E1/E2
separation and changed-input detection."""
import gzip
import json
import unittest

from tests.helpers import ROOT, synthetic_minif2f, synthetic_putnam, tmpdir, write_jsonl
from tests.test_datasets import MockRepl

from atp import pipeline
from atp.artifacts import Status
from atp.config import Config
from atp.status import PENDING_REVIEW

DECLS = [
    {"name": "Nat.succ_le_iff", "kind": "theorem", "module": "Mathlib.Order.Basic", "type": "∀ {m n : ℕ}, m.succ ≤ n ↔ m < n", "doc": None},
    {"name": "Finset.sum_range_succ", "kind": "theorem", "module": "Mathlib.Algebra.BigOperators.Basic",
     "type": "∀ (f : ℕ → M) (n : ℕ), ∑ x ∈ Finset.range (n + 1), f x = ∑ x ∈ Finset.range n, f x + f n", "doc": None},
    {"name": "Nat.Prime.two_le", "kind": "theorem", "module": "Mathlib.Data.Nat.Prime", "type": "∀ {p : ℕ}, p.Prime → 2 ≤ p", "doc": "x"},
    {"name": "Real.sqrt_lt_sqrt", "kind": "theorem", "module": "Mathlib.Analysis.Sqrt", "type": "∀ {x y : ℝ}, 0 ≤ x → x < y → √x < √y", "doc": None},
    {"name": "Abs.abs_sub_lt_iff", "kind": "theorem", "module": "Mathlib.Order.Abs", "type": "|a - b| < c ↔ a - b < c ∧ b - a < c", "doc": None},
]


def make_ws(root, env_overrides=None):
    cfg = Config.load(ROOT / "configs", overrides={
        "paths": {"drive_root": str(root / "drive"), "local_root": str(root / "local")},
        "selection": {"pilot": {"minif2f": 5, "putnambench": 3}, "test": {"minif2f": 12, "putnambench": 5}},
        **(env_overrides or {})})
    ws = pipeline.Workspace(cfg)
    ws.init()
    return ws


def write_raw(ws, mf, rows, txt):
    raw = ws.datasets_dir / "raw"
    write_jsonl(raw / "minif2f_deepseek" / "minif2f.jsonl", mf)
    write_jsonl(raw / "minif2f_goedel" / "minif2f.jsonl",
                [{"name": r["name"], "formal_statement": r["header"] + r["formal_statement"]} for r in mf if r["split"] == "test"])
    write_jsonl(raw / "putnam_rewrite" / "putnam_rewrite_solved.jsonl", rows)
    (raw / "putnam_split").mkdir(parents=True, exist_ok=True)
    (raw / "putnam_split" / "putnam_rewrite_solved_train_test_split.txt").write_text(txt, encoding="utf-8")
    (ws.datasets_dir / "sources_lock.json").write_text("{}", encoding="utf-8")


def fake_lean_checkout(ws, env):
    m = ws.mathlib_dir(env)
    (m / "Mathlib" / "Order").mkdir(parents=True, exist_ok=True)
    (m / "Mathlib" / "Order" / "Basic.lean").write_text("theorem Nat.succ_le_iff : True := trivial", encoding="utf-8")
    (m / "Archive" / "Imo").mkdir(parents=True, exist_ok=True)
    (m / "Archive" / "Imo" / "Imo1964Q1.lean").write_text("-- solution", encoding="utf-8")


def fake_decls_artifact(ws, env):
    name = pipeline.decls_name(ws, env)
    d = ws.artifacts.begin(name)
    with gzip.open(d / "decls.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in DECLS:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (d / "modules.txt").write_text("Mathlib.Order.Basic\nMathlib.Data.Nat.Prime\nAesop\n", encoding="utf-8")
    ws.artifacts.commit(name, metadata={"provenance": pipeline.decls_provenance(ws, env), "n_declarations": len(DECLS)})
    return name


class TestPipelineDryRun(unittest.TestCase):
    def test_full_dataset_pipeline(self):
        root = tmpdir()
        ws = make_ws(root)
        mf = synthetic_minif2f()
        mf[3]["formal_statement"] = mf[3]["formal_statement"].replace("x = 4", "x = BAD")    # deterministic failure
        mf[4]["formal_statement"] = mf[4]["formal_statement"].replace("x = 5", "x = 5 ∧ SLOW") # persistent timeout
        rows, txt = synthetic_putnam()
        write_raw(ws, mf, rows, txt)
        st = ws.status

        st.run("parse_compare", lambda: pipeline.step_parse_and_compare(ws, with_numina=False))
        st.run("duplicates", lambda: pipeline.step_duplicates(ws))
        aud = st.run("audit", lambda: pipeline.step_audit(ws, "E1", checker=MockRepl()))
        self.assertIn("minif2f/" + mf[3]["name"], aud["rule_exclusions"])
        self.assertIn("minif2f/" + mf[4]["name"], {i["problem_id"] for i in aud["review_items"]})
        self.assertNotIn("minif2f/" + mf[4]["name"], aud["rule_exclusions"])       # timeout != exclusion

        prov = st.run("provisional_splits", lambda: pipeline.step_provisional_splits(ws, "E1"))
        self.assertEqual(prov["status"], "PROVISIONAL")
        self.assertEqual(ws.artifacts.status("splits_frozen"), Status.ABSENT)      # nothing frozen yet

        fake_lean_checkout(ws, "E1")
        fake_decls_artifact(ws, "E1")
        ix = pipeline.step_index(ws, "E1")
        self.assertTrue(ix["metadata"]["rebuild_identical"] and ix["metadata"]["reload_identical"])
        self.assertEqual(pipeline.step_index(ws, "E1")["metadata"]["fingerprint"], ix["metadata"]["fingerprint"])  # reuse
        lk = pipeline.step_leakage(ws, "E1")
        self.assertTrue(lk["L1_import_accessibility"]["ok"])

        res = st.run("freeze_splits", lambda: pipeline.step_review_and_freeze(ws, "E1"))
        self.assertEqual(st.get("freeze_splits"), PENDING_REVIEW)                   # review item -> not frozen
        self.assertEqual(ws.artifacts.status("splits_frozen"), Status.ABSENT)
        tmpl = json.loads((ws.review_dir / "split_decisions_TEMPLATE.json").read_text(encoding="utf-8"))
        self.assertIn("P2:minif2f/" + mf[4]["name"], tmpl["decisions"])
        dec = dict(tmpl, decisions={k: "keep" for k in tmpl["decisions"]})
        (ws.review_dir / "split_decisions.json").write_text(json.dumps(dec), encoding="utf-8")
        with self.assertRaises(pipeline.StepError):                                 # 'keep' invalid for P2
            pipeline.step_review_and_freeze(ws, "E1")
        dec["decisions"] = {k: ("exclude" if k.startswith("P2:") else "keep") for k in tmpl["decisions"]}
        (ws.review_dir / "split_decisions.json").write_text(json.dumps(dec), encoding="utf-8")
        frozen = st.run("freeze_splits", lambda: pipeline.step_review_and_freeze(ws, "E1"))
        self.assertEqual(frozen["status"], "FROZEN")
        req = set(json.loads((ROOT / "schemas" / "split_manifest.schema.json").read_text(encoding="utf-8"))["required"])
        self.assertTrue(req <= set(frozen), req - set(frozen))
        self.assertTrue(req <= set(prov), req - set(prov))
        self.assertEqual(ws.artifacts.status("splits_frozen"), Status.COMPLETE)
        self.assertNotIn("minif2f/" + mf[3]["name"], frozen["dev"] + frozen["test"])
        again = pipeline.step_review_and_freeze(ws, "E1")                           # idempotent
        self.assertEqual(again["fingerprint"], frozen["fingerprint"])
        bundle = pipeline.make_bundle(ws)
        self.assertIn("EXECUTION_IN_PROGRESS", bundle.name)                         # not all steps run -> labelled

        # changed input -> stale reports are detected, never silently reused
        mf[0]["formal_statement"] = mf[0]["formal_statement"].replace(": x +", ": 0 + x +")
        write_raw(ws, mf, rows, txt)
        with self.assertRaises(pipeline.StepError):
            pipeline.step_provisional_splits(ws, "E1")

    def test_env_switch_uses_separate_artifacts_and_audits(self):
        root = tmpdir()
        ws = make_ws(root)
        rows, txt = synthetic_putnam()
        write_raw(ws, synthetic_minif2f(), rows, txt)
        self.assertNotEqual(pipeline.decls_name(ws, "E1"), pipeline.decls_name(ws, "E2"))
        self.assertNotEqual(pipeline.audit_id(ws, "E1"), pipeline.audit_id(ws, "E2"))
        pipeline.step_audit(ws, "E1", checker=MockRepl())
        ws.report("duplicates", pipeline.step_duplicates(ws))
        with self.assertRaises(pipeline.StepError):          # E2 audit report missing -> cannot use E1's
            pipeline.step_provisional_splits(ws, "E2")
        fake_lean_checkout(ws, "E1")
        fake_decls_artifact(ws, "E1")
        with self.assertRaises(pipeline.StepError):          # E2 index cannot be built from E1 declarations
            pipeline.step_index(ws, "E2")

    def test_changed_config_changes_index_identity(self):
        root = tmpdir()
        ws = make_ws(root)
        rows, txt = synthetic_putnam()
        write_raw(ws, synthetic_minif2f(), rows, txt)
        p = pipeline.load_problems(ws)
        n1 = pipeline.index_name(ws, "E1", p)
        ws2 = make_ws(root, {"retrieval": {"bm25_k1": 1.2}})
        self.assertNotEqual(n1, pipeline.index_name(ws2, "E1", p))


if __name__ == "__main__":
    unittest.main()
