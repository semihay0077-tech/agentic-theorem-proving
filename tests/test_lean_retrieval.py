"""Lean message classification, REPL protocol (with a fake REPL process), toolchain helpers, BM25, corpus
filtering, leakage checks, model interface. No Lean installation is needed."""
import gzip
import json
import os
import sys
import textwrap
import time
import unittest
from pathlib import Path

from tests.helpers import ROOT, tmpdir, write_jsonl

from atp import pipeline
from atp.lean import messages as M
from atp.lean import toolchain as tc
from atp.lean.repl import LeanRepl, ReplImportTimeout, ReplStartupTimeout
from atp.model import GenerationRequest, MockGenerator
from atp.model.interfaces import SamplingConfig
from atp.retrieval import corpus, leakage
from atp.retrieval.bm25 import BM25Index, document_tokens, tokenize

FAKE_REPL = textwrap.dedent(r'''
    import json, sys, time
    env = -1
    buf = []
    for line in sys.stdin:
        if line.strip():
            buf.append(line); continue
        if not buf: continue
        cmd = json.loads("".join(buf)); buf = []
        c = cmd.get("cmd", "")
        if "HANG" in c:
            time.sleep(60)
        env += 1
        msgs = []
        if "sorry" in c:
            msgs.append({"severity": "warning", "pos": {"line": 1, "column": 0}, "endPos": None,
                         "data": "declaration uses 'sorry'"})
        if "BAD" in c:
            msgs.append({"severity": "error", "pos": {"line": 1, "column": 5}, "endPos": None,
                         "data": "unknown identifier 'BAD'"})
        # Like the pinned REPL (IO.println), never flush: on a pipe the reply stays in the buffer.
        print(json.dumps({"env": env, "messages": msgs}, indent=1)); print()
        if "--flush" in sys.argv: sys.stdout.flush()
''')


class TestMessages(unittest.TestCase):
    def test_audit_classification(self):
        ok = M.LeanResponse(env=1, messages=[M.LeanMessage("warning", "declaration uses 'sorry'")])
        self.assertEqual(M.classify_statement_audit(ok), M.AuditStatus.ELABORATES_WITH_PLACEHOLDER)
        err = M.LeanResponse(env=1, messages=[M.LeanMessage("error", "type mismatch")])
        self.assertEqual(M.classify_statement_audit(err), M.AuditStatus.STATEMENT_ERROR)
        nos = M.LeanResponse(env=1, messages=[])
        self.assertEqual(M.classify_statement_audit(nos), M.AuditStatus.NO_PLACEHOLDER_WARNING)
        self.assertEqual(M.classify_statement_audit(M.LeanResponse(timeout=True)), M.AuditStatus.TIMEOUT)
        self.assertEqual(M.classify_statement_audit(M.LeanResponse.from_json({"message": "Unknown environment."})),
                         M.AuditStatus.REPL_FAILURE)

    def test_taxonomy(self):
        self.assertEqual(M.categorize_error("unknown identifier 'foo'")[0], "E2")
        self.assertEqual(M.categorize_error("linarith failed to find a contradiction")[0], "E6")
        self.assertEqual(M.categorize_error("unsolved goals\nx : ℕ ⊢ x = x")[0], "E5")
        self.assertEqual(M.categorize_error("something else")[0], "E10")

    def test_exact_probe_parse(self):
        r = M.LeanResponse(env=2, messages=[M.LeanMessage("info", "Try this: exact Nat.le_refl n")])
        self.assertEqual(M.parse_exact_probe(r), "exact Nat.le_refl n")
        self.assertIsNone(M.parse_exact_probe(M.LeanResponse(env=2, messages=[M.LeanMessage("error", "x")])))


class TestReplProtocol(unittest.TestCase):
    def setUp(self):
        self.d = tmpdir()
        (self.d / "fake_repl.py").write_text(FAKE_REPL, encoding="utf-8")
        self.noflush = [sys.executable, str(self.d / "fake_repl.py")]
        # Without pseudo-terminals (Windows) the protocol tests need a REPL that flushes.
        self.cmd = self.noflush if os.name == "posix" else self.noflush + ["--flush"]

    def test_unflushed_reply_on_pipe_is_a_startup_timeout(self):
        # Reproduces the Colab failure of 2026-12-12: the reply never leaves the REPL's stdout buffer.
        r = LeanRepl(self.d, cmd=self.noflush, header="import Mathlib", startup_timeout=3, use_pty=False)
        with self.assertRaises(ReplStartupTimeout):
            r.start()
        self.assertIsNone(r.proc)          # nothing left running after a failed start

    @unittest.skipUnless(os.name == "posix", "pseudo-terminals need Linux (runs in Colab)")
    def test_unflushed_reply_arrives_through_pty(self):
        with LeanRepl(self.d, cmd=self.noflush, header="import Mathlib", startup_timeout=20, import_timeout=20) as r:
            self.assertTrue(r.use_pty)
            a = r.check("theorem t : True := by\n  sorry -- " + "x" * 20000, timeout=20)   # > 4096-byte line
            self.assertTrue(a.has_sorry_warning and not a.errors)

    @unittest.skipUnless(os.name == "posix", "process groups need Linux (runs in Colab)")
    def test_close_kills_child_of_launcher(self):
        # `lake exe repl` starts the REPL as a child process; closing must kill that child too.
        launcher = self.d / "launcher.py"
        launcher.write_text("import subprocess, sys\np = subprocess.Popen(sys.argv[1:])\n"
                            "open('child.pid', 'w').write(str(p.pid))\np.wait()\n", encoding="utf-8")
        r = LeanRepl(self.d, cmd=[sys.executable, str(launcher), *self.noflush], startup_timeout=20)
        r.start()
        pid = int((self.d / "child.pid").read_text())
        r.close()
        for _ in range(50):
            try:
                state = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
            except OSError:
                return
            if state == "Z":
                return
            time.sleep(0.1)
        self.fail("REPL child process survived close()")

    def test_import_timeout_is_distinct_from_startup_timeout(self):
        r = LeanRepl(self.d, cmd=self.cmd, header="HANG", startup_timeout=20, import_timeout=1)
        with self.assertRaises(ReplImportTimeout):
            r.start()
        self.assertIsNone(r.proc)

    def test_stderr_and_launcher_lines_do_not_break_framing(self):
        noisy = self.d / "noisy.py"
        noisy.write_text("import sys\nprint('info: building REPL'); sys.stderr.write('warning: noise\\n')\n" + FAKE_REPL,
                         encoding="utf-8")
        with LeanRepl(self.d, cmd=[sys.executable, str(noisy), *self.cmd[2:]], header="import Mathlib",
                      startup_timeout=20, import_timeout=20) as r:
            self.assertTrue(r.check("theorem t : True := by\n  sorry", timeout=20).has_sorry_warning)

    def test_header_env_and_checks(self):
        with LeanRepl(self.d, cmd=self.cmd, header="import Mathlib", import_timeout=20) as r:
            self.assertEqual(r.header_env, 1)      # environment 0 is the startup check
            a = r.check("theorem t : True := by\n  sorry", timeout=20)
            self.assertTrue(a.has_sorry_warning and not a.errors)
            b = r.check("theorem t : BAD := by\n  sorry", timeout=20)
            self.assertEqual(M.classify_statement_audit(b), M.AuditStatus.STATEMENT_ERROR)

    def test_timeout_restarts(self):
        with LeanRepl(self.d, cmd=self.cmd, header="import Mathlib", import_timeout=20) as r:
            t = r.check("HANG", timeout=1.5)
            self.assertTrue(t.timeout)
            self.assertEqual(r.restarts, 1)
            ok = r.check("theorem t : True := by\n  sorry", timeout=20)   # usable after restart
            self.assertTrue(ok.has_sorry_warning)


class TestToolchainHelpers(unittest.TestCase):
    def test_verify_provenance(self):
        cand = {"commit": "a" * 40, "expected_toolchain": "leanprover/lean4:v4.9.0",
                "expected_repl_package": {"name": "REPL", "rev": "r1"}}
        prov = {"head": "a" * 40, "toolchain": "leanprover/lean4:v4.9.0", "packages": [{"name": "REPL", "rev": "r1"}]}
        self.assertEqual(tc.verify_provenance(prov, cand), [])
        bad = {**prov, "toolchain": "leanprover/lean4:v4.10.0", "packages": []}
        self.assertEqual(len(tc.verify_provenance(bad, cand)), 2)

    def test_corrupt_output_detection(self):
        log = "error: failed to read file '.lake/build/lib/Mathlib/Data/Foo.olean', invalid header"
        self.assertEqual(tc.corrupt_outputs(log), [".lake/build/lib/Mathlib/Data/Foo.olean"])
        d = tmpdir()
        p = d / ".lake/build/lib/Mathlib/Data"; p.mkdir(parents=True)
        (p / "Foo.olean").write_bytes(b"x"); (p / "Foo.ilean").write_bytes(b"x")
        removed = tc.repair_corrupt_outputs(d, log)
        self.assertEqual(len(removed), 2)

    def test_extractor_template_placeholders(self):
        t = (ROOT / "lean" / "Extract.lean.template").read_text(encoding="utf-8")
        self.assertIn("__DECLS__", t); self.assertIn("__MODULES__", t)
        self.assertIn("import Mathlib", t)
        self.assertNotIn("import Archive", t)
        self.assertNotIn("moduleNames[", t)                     # ModuleIdx is not reducible to Nat in Lean 4.9
        self.assertIn("idx.toNat", t)
        self.assertIn("PrettyPrinter.ppExpr", t)                # Meta.ppExpr returns an error text, never throws
        out = pipeline.render_extractor(ROOT / "lean" / "Extract.lean.template", Path("/x/d.jsonl"), Path("/x/m.txt"),
                                        tmpdir() / "E.lean", limit=7).read_text(encoding="utf-8")
        for ph in ("__DECLS__", "__MODULES__", "__LIMIT__"):
            self.assertNotIn(ph, out)
        self.assertTrue(out.rstrip().endswith(" 7"))


class TestExtractionValidation(unittest.TestCase):
    """Synthetic extractor output (no Lean)."""
    def _run(self, change=lambda recs: None, pp=0, written=None, done=True):
        d = tmpdir()
        recs = [{"name": n, "kind": "theorem", "module": m, "type": "T", "doc": None}
                for n, m in pipeline.EXTRACT_PROBES.items()]
        change(recs)
        mods = d / "modules.txt"
        mods.write_text("\n".join(pipeline.EXTRACT_PROBES.values()) + "\n", encoding="utf-8")
        out = "x.lean:1:0: info: [atp_extract] constants in environment: 400000\n"
        if done:
            out += (f"[atp_extract] done: written={written or len(recs)} pp_errors={pp} no_module=9 "
                    "processed=5004 loop_ms=2500\n")
        return pipeline.validate_extraction(write_jsonl(d / "decls.jsonl", recs), mods, out)

    def test_valid(self):
        st = self._run()
        self.assertEqual((st["n_declarations"], st["constants_in_environment"], st["loop_seconds"]), (4, 400000, 2.5))

    def test_defects_are_rejected(self):
        for kw in (dict(change=lambda r: r[1].update(module="Mathlib.Data.Real.Sqrt")),      # shifted module index
                   dict(change=lambda r: r[0].update(module="?")),
                   dict(change=lambda r: r[0].update(type="failed to pretty print expression (use ...)")),
                   dict(change=lambda r: r.pop()), dict(written=9), dict(pp=3), dict(done=False)):
            with self.assertRaises(pipeline.StepError):
                self._run(**kw)


DECLS = [
    {"name": "Nat.Prime.two_le", "kind": "theorem", "module": "Mathlib.Data.Nat.Prime.Basic",
     "type": "∀ {p : ℕ}, Nat.Prime p → 2 ≤ p", "doc": "A prime is at least two."},
    {"name": "Finset.sum_range_succ", "kind": "theorem", "module": "Mathlib.Algebra.BigOperators.Basic",
     "type": "∀ (f : ℕ → M) (n : ℕ), ∑ x ∈ Finset.range (n + 1), f x = ∑ x ∈ Finset.range n, f x + f n", "doc": None},
    {"name": "Imo1964Q1.foo", "kind": "theorem", "module": "Archive.Imo.Imo1964Q1", "type": "True", "doc": None},
    {"name": "Nat.rec", "kind": "rec", "module": "Init.Prelude", "type": "x", "doc": None},
    {"name": "Foo._proof_1", "kind": "theorem", "module": "Mathlib.Foo", "type": "x", "doc": None},
    {"name": "Real.sqrt_lt_sqrt", "kind": "theorem", "module": "Mathlib.Analysis.SpecialFunctions.Sqrt",
     "type": "∀ {x y : ℝ}, 0 ≤ x → x < y → √x < √y", "doc": None},
    {"name": "mathd_algebra_478", "kind": "theorem", "module": "Mathlib.Bogus", "type": "True", "doc": None},
]
RCFG = {"include_module_prefixes": ["Mathlib."], "exclude_module_prefixes": ["Archive", "Counterexamples"],
        "exclude_kinds": ["rec", "quot", "ctor"], "include_docstrings": True}


class TestRetrieval(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Nat.Prime.two_le"), ["nat", "prime", "two", "le"])
        self.assertIn("sqrt", tokenize("Real.sqrtLtSqrt"))

    def test_corpus_filters(self):
        d = tmpdir()
        src = write_jsonl(d / "decls.jsonl", DECLS)
        stats = corpus.build_corpus(src, d / "corpus.jsonl", RCFG, {"mathd_algebra_478"})
        names = [r["name"] for r in corpus.read_decls(d / "corpus.jsonl")]
        self.assertEqual(sorted(names), ["Finset.sum_range_succ", "Nat.Prime.two_le", "Real.sqrt_lt_sqrt"])
        ex = stats["excluded_by_reason"]
        self.assertEqual(ex.get("module_excluded:Archive"), 1)
        self.assertEqual(ex.get("benchmark_name_match"), 1)

    def test_bm25_deterministic_and_persistent(self):
        docs = [(r["name"], document_tokens(r)) for r in DECLS[:2] + DECLS[5:6]]
        i1, i2 = BM25Index.build(docs), BM25Index.build(docs)
        self.assertEqual(i1.fingerprint(), i2.fingerprint())
        top = i1.search(tokenize("prime two"), k=2)
        self.assertEqual(top[0][0], "Nat.Prime.two_le")
        p = tmpdir() / "idx.json.gz"
        i1.save(p)
        i3 = BM25Index.load(p)
        self.assertEqual(i3.fingerprint(), i1.fingerprint())
        self.assertEqual(i3.search(tokenize("sqrt"), 1), i1.search(tokenize("sqrt"), 1))
        excl = [n for n, _ in i1.search(tokenize("prime le"), 3, exclude={"Nat.Prime.two_le"})]
        self.assertNotIn("Nat.Prime.two_le", excl)

    def test_tie_break_by_index(self):
        idx = BM25Index.build([("b", ["x"]), ("a", ["x"])])
        self.assertEqual([n for n, _ in idx.search(["x"], 2)], ["b", "a"])


class TestLeakage(unittest.TestCase):
    def test_accessibility(self):
        ok = leakage.accessibility_check(["Mathlib.Data.Nat", "Aesop"], ["Archive", "Counterexamples"])
        self.assertTrue(ok["ok"])
        bad = leakage.accessibility_check(["Archive.Imo.Imo1964Q1"], ["Archive"])
        self.assertFalse(bad["ok"])

    def test_archive_overlap(self):
        d = tmpdir()
        (d / "Archive" / "Imo").mkdir(parents=True)
        (d / "Archive" / "Imo" / "Imo1964Q1.lean").write_text("theorem imo1964_q1 : True := trivial", encoding="utf-8")
        res = leakage.archive_overlap(d, ["imo_1964_p1", "imo_1990_p3"])
        self.assertEqual([o["benchmark"] for o in res["overlaps"]], ["imo_1964_p1"])

    def test_name_matches(self):
        hits = leakage.name_matches(["Imo1964Q1.main", "Nat.add_comm", "putnam_1988_b1_aux"],
                                    ["imo_1964_p1", "putnam_1988_b1"])
        self.assertEqual({h["declaration"] for h in hits}, {"Imo1964Q1.main", "putnam_1988_b1_aux"})

    def test_similarity_flags(self):
        docs = [(r["name"], document_tokens(r, 1, False)) for r in DECLS]
        idx = BM25Index.build(docs)
        types = {r["name"]: r["type"] for r in DECLS}
        flags = leakage.statement_similarity_flags(
            idx, types, {"P": "∀ {x y : ℝ}, 0 ≤ x → x < y → √x < √y"}, k=5, threshold=0.8)
        self.assertEqual([f["declaration"] for f in flags], ["Real.sqrt_lt_sqrt"])


class TestModelInterface(unittest.TestCase):
    def test_mock_generator(self):
        g = MockGenerator({"u:0": "```lean4\ntheorem t : True := trivial\n```"})
        req = GenerationRequest("u:0", (("user", "prove"),), max_new_tokens=50, seed=7,
                                sampling=SamplingConfig(0.6, 0.95, 20))
        res = g.generate([req])[0]
        self.assertEqual(res.finish_reason, "stop")
        self.assertEqual(len(req.prompt_hash()), 64)
        self.assertEqual(g.describe()["backend"], "mock")


if __name__ == "__main__":
    unittest.main()
