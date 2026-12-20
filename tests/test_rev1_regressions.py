"""Rev1 regression tests: versioned snapshots, torn JSONL writes, status/fail-fast, provenance, corrections,
interrupted git checkout."""
import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

from tests.helpers import ROOT, tmpdir

from atp.artifacts import ArtifactStore, Status
from atp.config import Config
from atp.datasets import corrections
from atp.eventlog import EventLog, JsonlCheckpoint
from atp.lean import toolchain as tc
from atp.lean.snapshots import BuildSnapshots
from atp.provenance import artifact_name, lean_env_provenance
from atp.status import FAILED, IN_PROGRESS, OK, PENDING_REVIEW, BlockedError, MANDATORY, StatusTracker

GB = 2**30


def fake_build(base: Path, n_oleans: int) -> Path:
    m = base / "mathlib4"
    lib = m / ".lake" / "build" / "lib" / "Mathlib"
    lib.mkdir(parents=True, exist_ok=True)
    for i in range(n_oleans):
        (lib / f"M{i}.olean").write_bytes(os.urandom(256))
    (m / "lean-toolchain").write_text("leanprover/lean4:v4.9.0-rc1\n")
    return m


class TestVersionedSnapshots(unittest.TestCase):
    def setUp(self):
        self.base = tmpdir()
        self.store = ArtifactStore(self.base / "drive" / "artifacts")
        self.snaps = BuildSnapshots(self.store, "E1", self.base / "localtmp", free_space=lambda p: 100 * GB)

    def _restore_count(self):
        out = tmpdir()
        r = self.snaps.restore(out)
        n = len(list((out / "mathlib4" / ".lake" / "build" / "lib" / "Mathlib").glob("*.olean"))) if r["restored"] else 0
        return r, n

    def test_three_interrupted_chunks_then_complete(self):
        src = self.base / "local"
        for chunk, n in enumerate((3, 6, 9), 1):           # three consecutive interrupted build chunks
            m = fake_build(src, n)
            res = self.snaps.save(m, {"mathlib_oleans": n})
            self.assertEqual(res["result"], "saved", res)
            names = [x for _, x in self.snaps.snapshot_names()]
            self.assertEqual(names, [f"lean_E1_snap_{chunk:04d}"])   # no accumulation
            r, count = self._restore_count()
            self.assertEqual((r["restored"], count), (f"lean_E1_snap_{chunk:04d}", n))
        m = fake_build(src, 12)
        res = self.snaps.save(m, {"mathlib_oleans": 12}, final=True)
        self.assertEqual(res["result"], "saved")
        self.assertEqual(self.snaps.snapshot_names(), [])              # snapshots removed after final
        r, count = self._restore_count()
        self.assertEqual((r["restored"], r["final"], count), ("lean_E1_final", True, 12))
        again = self.snaps.save(m, {"mathlib_oleans": 12}, final=True)  # idempotent after completion
        self.assertEqual(again["result"], "already_final")
        self.assertEqual(self.store.status("lean_E1_final"), Status.COMPLETE)

    def test_interrupted_upload_keeps_previous(self):
        src = self.base / "local"
        self.snaps.save(fake_build(src, 4), {"mathlib_oleans": 4})

        def broken_copy(a, b):
            with open(a, "rb") as fa, open(b, "wb") as fb:
                fb.write(fa.read()[:100])
            raise OSError("simulated connection loss during upload")

        snaps2 = BuildSnapshots(self.store, "E1", self.base / "localtmp", free_space=lambda p: 100 * GB, copy=broken_copy)
        res = snaps2.save(fake_build(src, 8), {"mathlib_oleans": 8})
        self.assertEqual(res["result"], "failed")
        self.assertTrue(res["previous_kept"])
        self.assertEqual([n for _, n in self.snaps.snapshot_names()], ["lean_E1_snap_0001"])
        r, count = self._restore_count()
        self.assertEqual((r["restored"], count), ("lean_E1_snap_0001", 4))

    def test_killed_during_upload_leaves_partial_that_is_skipped_and_cleaned(self):
        src = self.base / "local"
        self.snaps.save(fake_build(src, 4), {"mathlib_oleans": 4})
        d = self.store.begin("lean_E1_snap_0002")                # process killed: new artifact stays PARTIAL
        (d / "mathlib4.tar.gz.part").write_bytes(b"partial")
        r, count = self._restore_count()
        self.assertEqual((r["restored"], count), ("lean_E1_snap_0001", 4))
        self.assertEqual(r["skipped_invalid"][0]["name"], "lean_E1_snap_0002")
        res = self.snaps.save(fake_build(src, 7), {"mathlib_oleans": 7})
        self.assertEqual(res["name"], "lean_E1_snap_0003")
        self.assertEqual([n for _, n in self.snaps.snapshot_names()], ["lean_E1_snap_0003"])

    def test_checksum_failure_keeps_previous(self):
        src = self.base / "local"
        self.snaps.save(fake_build(src, 4), {"mathlib_oleans": 4})

        def corrupting_copy(a, b):
            shutil.copyfile(a, b)
            with open(b, "r+b") as fh:
                fh.seek(10); fh.write(b"\xff\xff\xff")

        snaps2 = BuildSnapshots(self.store, "E1", self.base / "localtmp", free_space=lambda p: 100 * GB,
                                copy=corrupting_copy)
        res = snaps2.save(fake_build(src, 8), {"mathlib_oleans": 8})
        self.assertEqual(res["result"], "failed")
        self.assertEqual([n for _, n in self.snaps.snapshot_names()], ["lean_E1_snap_0001"])

    def test_insufficient_storage_keeps_previous(self):
        src = self.base / "local"
        self.snaps.save(fake_build(src, 4), {"mathlib_oleans": 4})
        small = BuildSnapshots(self.store, "E1", self.base / "localtmp", free_space=lambda p: 1024)
        res = small.save(fake_build(src, 8), {"mathlib_oleans": 8})
        self.assertEqual(res["result"], "skipped_insufficient_storage")
        self.assertEqual([n for _, n in self.snaps.snapshot_names()], ["lean_E1_snap_0001"])
        self.assertEqual(list((self.base / "localtmp").glob("*")), [])   # no local staging left behind

    def test_corrupt_snapshot_never_restored(self):
        src = self.base / "local"
        self.snaps.save(fake_build(src, 4), {"mathlib_oleans": 4})
        arc = next(p for p in self.store.path("lean_E1_snap_0001").iterdir() if p.name.startswith("mathlib4"))
        data = arc.read_bytes(); arc.write_bytes(data[:-10] + b"0123456789")
        r = self.snaps.restore(tmpdir())
        self.assertIsNone(r["restored"])
        self.assertEqual(r["skipped_invalid"][0]["status"], "CORRUPT")

    def test_envs_are_separate(self):
        src = self.base / "local"
        self.snaps.save(fake_build(src, 4), {"mathlib_oleans": 4})
        e2 = BuildSnapshots(self.store, "E2", self.base / "localtmp", free_space=lambda p: 100 * GB)
        self.assertIsNone(e2.restore(tmpdir())["restored"])


class TestTornJsonl(unittest.TestCase):
    def test_torn_final_record_then_append(self):
        p = tmpdir() / "ck.jsonl"
        ck = JsonlCheckpoint(p)
        ck.add("k1", v=1); ck.add("k2", v=2)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write('{"ts": "x", "event": "result", "key": "k3", "v": 3')    # torn, no newline
        ck2 = JsonlCheckpoint(p)                                              # resume after disconnect
        ck2.add("k4", v=4)                                                    # new valid record after torn write
        recs = JsonlCheckpoint(p).records()
        self.assertEqual(sorted(recs), ["k1", "k2", "k4"])
        self.assertEqual(recs["k4"]["v"], 4)
        torn = Path(str(p) + ".torn").read_text(encoding="utf-8")
        self.assertIn('"k3"', torn)                                           # fragment preserved

    def test_append_directly_after_torn_write_same_object(self):
        p = tmpdir() / "ev.jsonl"
        log = EventLog(p)
        log.append("a")
        with open(p, "a", encoding="utf-8") as fh:
            fh.write('{"partial": tru')
        log.append("b")                       # same process, no re-init: append() must still recover first
        self.assertEqual([r["event"] for r in EventLog(p).read()], ["a", "b"])

    def test_repeated_resume(self):
        p = tmpdir() / "ck.jsonl"
        for i in range(5):
            ck = JsonlCheckpoint(p)
            self.assertEqual(len(ck.done()), i)
            ck.add(f"k{i}", v=i)
            with open(p, "a", encoding="utf-8") as fh:
                fh.write('{"torn": ')          # every session ends with a torn write
        self.assertEqual(sorted(JsonlCheckpoint(p).done()), [f"k{i}" for i in range(5)])

    def test_corrupted_records_followed_by_valid(self):
        p = tmpdir() / "ck.jsonl"
        ck = JsonlCheckpoint(p)
        ck.add("k1", v=1)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write("not json at all\n")
            fh.write('{"event": "result", "key": "kx", "_crc": "000000000000"}\n')   # bad checksum
        ck.add("k2", v=2)
        log = EventLog(p)
        recs = [r for r in log.read()]
        self.assertEqual([r["key"] for r in recs], ["k1", "k2"])
        self.assertEqual(log.skipped, 2)

    def test_file_with_only_torn_fragment(self):
        p = tmpdir() / "ck.jsonl"
        p.write_text('{"event": "res', encoding="utf-8")
        ck = JsonlCheckpoint(p)
        ck.add("k1", v=1)
        self.assertEqual(sorted(ck.done()), ["k1"])


class TestStatusTracker(unittest.TestCase):
    def test_states_and_fail_fast(self):
        st = StatusTracker(tmpdir() / "status.json", "pkgA")
        self.assertEqual(st.overall(), "READY FOR EXECUTION")
        st.run("environment", lambda: {"x": 1})
        self.assertEqual(st.get("environment"), OK)
        self.assertEqual(st.overall(), "EXECUTION IN PROGRESS")
        with self.assertRaises(BlockedError):
            st.run("audit", lambda: {}, requires=("lean_smoke",))
        self.assertEqual(st.get("audit"), "NOT_RUN")                  # blocked step did not run
        with self.assertRaises(ValueError):
            st.run("lean_smoke", lambda: (_ for _ in ()).throw(ValueError("smoke failed")))
        self.assertEqual(st.get("lean_smoke"), FAILED)
        self.assertEqual(st.overall(), "BLOCKED")
        st.run("lean_setup", lambda: {"_step_state": IN_PROGRESS})
        self.assertEqual(st.get("lean_setup"), IN_PROGRESS)

    def test_pending_review_and_validated(self):
        st = StatusTracker(tmpdir() / "status.json", "pkgA")
        for s in MANDATORY:
            st.set(s, OK)
        self.assertEqual(st.overall(), "VALIDATED")
        st.set("freeze_splits", PENDING_REVIEW)
        self.assertEqual(st.overall(), "PENDING MANUAL REVIEW")

    def test_new_package_invalidates_old_records(self):
        p = tmpdir() / "status.json"
        old = StatusTracker(p, "pkgA")
        for s in MANDATORY:
            old.set(s, OK)
        new = StatusTracker(p, "pkgB")
        self.assertEqual(new.overall(), "READY FOR EXECUTION")
        self.assertEqual(new.get("audit"), "NOT_RUN")


class TestProvenanceAndCorrections(unittest.TestCase):
    def test_artifact_names_bind_env_and_inputs(self):
        cfg = Config.load(ROOT / "configs")
        p1, p2 = lean_env_provenance(cfg, "E1"), lean_env_provenance(cfg, "E2")
        self.assertNotEqual(artifact_name("mathlib_decls", "E1", p1), artifact_name("mathlib_decls", "E2", p2))
        changed = {**p1, "header_sha256": "x"}
        self.assertNotEqual(artifact_name("mathlib_decls", "E1", p1), artifact_name("mathlib_decls", "E1", changed))

    def test_notation_only_vs_substantive(self):
        a = "theorem t (n : ℕ) : ∑ k in Finset.range n, k = n * (n - 1) / 2 := by"
        b = "theorem t (n : ℕ) : ∑ k ∈ Finset.range n, k = n * (n - 1) / 2 := by"
        c = "theorem t (n : ℕ) (hn : 0 < n) : ∑ k ∈ Finset.range n, k = n * (n - 1) / 2 := by"
        self.assertEqual(corrections.notation_normalize(a), corrections.notation_normalize(b))
        self.assertNotEqual(corrections.notation_normalize(a), corrections.notation_normalize(c))

        class P:  # minimal Problem stand-in
            def __init__(s, name, st): s.name, s.formal_statement = name, st
        rep = corrections.compare_copies([P("t", a), P("u", a.replace("theorem t", "theorem u"))],
                                         {"t": b, "u": c.replace("theorem t", "theorem u")}, "numina")
        kinds = {d["name"]: d["kind"] for d in rep["differing"]}
        self.assertEqual(kinds, {"t": "notation_only", "u": "substantive_candidate"})

    def test_numina_revision_required(self):
        with self.assertRaises(ValueError):
            corrections.load_numina_test(tmpdir(), "main")
        cfg = Config.load(ROOT / "configs")
        self.assertEqual(len(cfg["datasets"]["sources"]["minif2f_numina"]["revision"]), 40)


@unittest.skipUnless(shutil.which("git"), "git not available")
class TestInterruptedCheckout(unittest.TestCase):
    def test_clone_tmp_and_recovery(self):
        base = tmpdir()
        repo = base / "upstream"
        repo.mkdir()
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        (repo / "lean-toolchain").write_text("leanprover/lean4:v4.9.0\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True, env=env)
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
        dest = base / "lean" / "mathlib4"
        leftover = dest.with_name("mathlib4.clone_tmp")
        leftover.mkdir(parents=True)
        (leftover / "junk").write_text("half-finished clone")           # simulated interrupted clone
        head = tc.clone_at_commit(str(repo), sha, dest)
        self.assertEqual(head, sha)
        self.assertFalse(leftover.exists())
        self.assertEqual(tc.clone_at_commit(str(repo), sha, dest), sha)  # idempotent
        bad = base / "lean2" / "mathlib4"
        bad.mkdir(parents=True)                                          # non-repo directory in the way
        with self.assertRaises(tc.ToolchainError):
            tc.clone_at_commit(str(repo), sha, bad)


if __name__ == "__main__":
    unittest.main()
