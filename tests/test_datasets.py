"""Dataset parsing, source locking, duplicate detection, split reproducibility, audit logic with a mock REPL."""
import unittest

from tests.helpers import HEADER, synthetic_minif2f, synthetic_putnam, tmpdir, write_jsonl

from atp.datasets import audit, dedup, loaders, sources, splits
from atp.eventlog import JsonlCheckpoint
from atp.lean.messages import AuditStatus, LeanMessage, LeanResponse

SEL = {"salt": "unit-test-salt", "pilot": {"minif2f": 5, "putnambench": 3},
       "test": {"minif2f": 12, "putnambench": 5}}


def _problems(d):
    mf = loaders.load_minif2f_deepseek(write_jsonl(d / "mf.jsonl", synthetic_minif2f()))
    rows, txt = synthetic_putnam()
    (d / "split.txt").write_text(txt, encoding="utf-8")
    pb = loaders.load_putnam_rewrite(write_jsonl(d / "pb.jsonl", rows), loaders.parse_putnam_split(d / "split.txt"), HEADER)
    return mf + pb


class TestLoaders(unittest.TestCase):
    def test_parse_counts_and_fields(self):
        ps = _problems(tmpdir())
        self.assertEqual(sum(p.dataset == "minif2f" for p in ps), 70)
        self.assertEqual(sum(p.dataset == "putnambench" and p.source_split == "train" for p in ps), 6)
        p = ps[0]
        self.assertTrue(p.audit_code().endswith("sorry"))
        self.assertNotIn("sorry", p.formal_statement)

    def test_split_file_count_mismatch(self):
        d = tmpdir()
        (d / "s.txt").write_text("Train (2 problems):\n  a\nTest (1 problems):\n  b\n", encoding="utf-8")
        with self.assertRaises(loaders.ParseError):
            loaders.parse_putnam_split(d / "s.txt")

    def test_name_mismatch_rejected(self):
        d = tmpdir()
        rows = [{"name": "foo", "split": "test", "formal_statement": "theorem bar : True := by", "header": HEADER}]
        with self.assertRaises(loaders.ParseError):
            loaders.load_minif2f_deepseek(write_jsonl(d / "x.jsonl", rows))

    def test_statement_with_sorry_rejected(self):
        d = tmpdir()
        rows = [{"name": "foo", "split": "test", "formal_statement": "theorem foo : True := by sorry", "header": HEADER}]
        with self.assertRaises(loaders.ParseError):
            loaders.load_minif2f_deepseek(write_jsonl(d / "x.jsonl", rows))

    def test_putnam_record_split_field_ignored(self):
        ps = _problems(tmpdir())
        tr = [p for p in ps if p.dataset == "putnambench" and p.source_split == "train"]
        self.assertTrue(all(p.extra["record_split_field"] == "test" for p in tr))  # file field says test; txt wins

    def test_strip_header(self):
        self.assertTrue(loaders.strip_header(HEADER + "theorem t : True := by").startswith("theorem t"))


class TestSources(unittest.TestCase):
    def test_lock_first_use_then_verify(self):
        d = tmpdir()
        src = {"s": {"repo": "o/r", "commit": "c" * 40, "path": "a/b.jsonl"}}
        payload = {"v": b"one"}
        rep = sources.acquire(src, d / "raw", d / "lock.json", fetch=lambda url: payload["v"])
        self.assertEqual(rep["s"]["status"], "downloaded+locked")
        rep = sources.acquire(src, d / "raw", d / "lock.json", fetch=lambda url: payload["v"])
        self.assertEqual(rep["s"]["status"], "cached")
        (d / "raw" / "s" / "b.jsonl").unlink()
        payload["v"] = b"two"   # upstream content changed -> must be refused
        with self.assertRaises(sources.SourceError):
            sources.acquire(src, d / "raw", d / "lock.json", fetch=lambda url: payload["v"])

    def test_raw_url_pinned(self):
        url = sources.raw_url({"repo": "o/r", "commit": "abc", "path": "x/y"})
        self.assertEqual(url, "https://raw.githubusercontent.com/o/r/abc/x/y")


class TestDedup(unittest.TestCase):
    def test_alpha_renaming_exact(self):
        a = "theorem p1 (x : ℕ) (h₀ : x = 2) : x + 1 = 3 := by"
        b = "theorem q9 (y : ℕ) (hy : y = 2) : y + 1 = 3 := by"
        self.assertEqual(dedup.normalize_statement(a), dedup.normalize_statement(b))
        res = dedup.find_duplicates([("A", "minif2f:dev", a), ("B", "minif2f:test", b)])
        self.assertEqual(res["exact_cross_partition"], [["A", "B"]])

    def test_near_duplicate(self):
        a = "theorem p (x : ℝ) (h : 3 * x + 7 = 22) : x = 5 := by"
        b = "theorem q (x : ℝ) (h : 3 * x + 7 = 23) : x = 5 := by"
        c = "theorem r (n : ℕ) (h : n % 7 = 3) : (2 * n) % 7 = 6 := by"
        # one changed digit in a short statement gives 5-gram Jaccard ~0.62 (measured); threshold chosen accordingly
        res = dedup.find_duplicates([("A", "d", a), ("B", "t", b), ("C", "t", c)], threshold=0.6)
        pairs = {(p["a"], p["b"]) for p in res["near_pairs"]}
        self.assertIn(("A", "B"), pairs)
        self.assertNotIn(("A", "C"), pairs)


class TestSplits(unittest.TestCase):
    def test_reproducible_disjoint_and_sized(self):
        ps = _problems(tmpdir())
        elig = {p.problem_id for p in ps}
        r1 = splits.build_splits(ps, elig, {}, SEL)
        r2 = splits.build_splits(list(reversed(ps)), elig, {}, SEL)
        self.assertEqual(r1["fingerprint"], r2["fingerprint"])          # input order irrelevant
        self.assertEqual(len([x for x in r1["test"] if x.startswith("minif2f")]), 12)
        self.assertEqual(len([x for x in r1["test"] if x.startswith("putnam")]), 5)
        self.assertTrue(set(r1["pilot"]) <= set(r1["dev"]))
        self.assertFalse(set(r1["dev"]) & set(r1["test"]))
        test_ids = {p.problem_id for p in ps if p.source_split in ("test",)}
        self.assertTrue(set(r1["test"]) <= test_ids)
        r3 = splits.build_splits(ps, elig, {}, {**SEL, "salt": "other"})
        self.assertNotEqual(r1["fingerprint"], r3["fingerprint"])

    def test_shortfall_reported_not_filled(self):
        ps = _problems(tmpdir())
        elig = {p.problem_id for p in ps if not p.problem_id.startswith("putnambench/putnam_199")}
        r = splits.build_splits(ps, elig, {}, SEL)
        self.assertTrue(any(s["dataset"] == "putnambench" for s in r["shortfalls"]))

    def test_exclusions_respected(self):
        ps = _problems(tmpdir())
        elig = {p.problem_id for p in ps}
        ex = {p.problem_id: "x" for p in ps if p.dataset == "minif2f" and p.source_split == "test"}
        r = splits.build_splits(ps, elig, ex, SEL)
        self.assertFalse(any(x.startswith("minif2f") for x in r["test"]))

    def test_allocation(self):
        self.assertEqual(sum(splits.allocate({"a": 10, "b": 5, "c": 1}, 8).values()), 8)
        self.assertEqual(splits.allocate({"a": 2}, 5), {"a": 2})


class MockRepl:
    """Mimics LeanRepl.check: statements containing 'BAD' fail, 'SLOW' time out."""

    def __init__(self):
        self.calls = 0

    def check(self, code, timeout):
        self.calls += 1
        if "BAD" in code:
            return LeanResponse(env=1, messages=[LeanMessage("error", "unknown identifier 'BAD'")])
        if "SLOW" in code:
            return LeanResponse(timeout=True)
        return LeanResponse(env=1, messages=[LeanMessage("warning", "declaration uses 'sorry'")])


class TestAuditMock(unittest.TestCase):
    def test_classification_and_resume(self):
        d = tmpdir()
        ps = _problems(d)[:6]
        ps[1].formal_statement = ps[1].formal_statement.replace("x = 2", "x = BAD")
        self.assertIn("BAD", ps[1].formal_statement)
        ps[2].formal_statement = "theorem " + ps[2].name + " : SLOW := by"
        ck = JsonlCheckpoint(d / "audit.jsonl", key_field="key")
        repl = MockRepl()
        recs = audit.audit_statements(ps[:3], repl, ck, "E1", max_attempts=3)
        self.assertEqual(repl.calls, 3)
        # "restart": the 3 new problems are checked once, and the persistent TIMEOUT is retried (attempt 2)
        recs = audit.audit_statements(ps, repl, JsonlCheckpoint(d / "audit.jsonl", key_field="key"), "E1", max_attempts=3)
        self.assertEqual(repl.calls, 7)
        recs = audit.audit_statements(ps, repl, JsonlCheckpoint(d / "audit.jsonl", key_field="key"), "E1", max_attempts=3)
        self.assertEqual(repl.calls, 8)      # attempt 3 for the timeout only
        recs = audit.audit_statements(ps, repl, JsonlCheckpoint(d / "audit.jsonl", key_field="key"), "E1", max_attempts=3)
        self.assertEqual(repl.calls, 8)      # attempts exhausted -> no more calls
        st = {r["problem_id"]: r for r in recs.values()}
        self.assertEqual(st[ps[0].problem_id]["status"], AuditStatus.ELABORATES_WITH_PLACEHOLDER.value)
        self.assertEqual(st[ps[2].problem_id]["status"], AuditStatus.TIMEOUT.value)
        self.assertEqual(st[ps[2].problem_id]["attempt"], 3)
        self.assertEqual(st[ps[2].problem_id]["timeout_s"], 480.0)   # doubled each attempt
        # transient failures are never rule-based exclusions; they become review items
        self.assertNotIn(ps[2].problem_id, audit.rule_exclusions(recs))
        self.assertIn(ps[2].problem_id, {i["problem_id"] for i in audit.review_items(recs)})
        self.assertIn(ps[1].problem_id, audit.rule_exclusions(recs))

    def test_changed_statement_is_reaudited(self):
        d = tmpdir()
        ps = _problems(d)[:2]
        ck = JsonlCheckpoint(d / "audit.jsonl", key_field="key")
        repl = MockRepl()
        audit.audit_statements(ps, repl, ck, "E1")
        ps[0].statement_sha256 = "0" * 64                         # statement fingerprint changed upstream
        recs = audit.audit_statements(ps, repl, JsonlCheckpoint(d / "audit.jsonl", key_field="key"), "E1")
        self.assertEqual(repl.calls, 3)
        self.assertEqual(len(recs), 2)

    def test_envs_do_not_share_records(self):
        d = tmpdir()
        ps = _problems(d)[:2]
        ck = JsonlCheckpoint(d / "audit.jsonl", key_field="key")
        repl = MockRepl()
        audit.audit_statements(ps, repl, ck, "E1_aaaa")
        recs_e2 = audit.audit_statements(ps, repl, JsonlCheckpoint(d / "audit.jsonl", key_field="key"), "E2_bbbb")
        self.assertEqual(repl.calls, 4)
        self.assertTrue(all(k.startswith("E2_bbbb::") for k in recs_e2))


if __name__ == "__main__":
    unittest.main()
