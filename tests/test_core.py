"""Configuration, integrity, artifacts (restore/corruption), event log / checkpoint recovery."""
import json
import os
import unittest
from pathlib import Path

from tests.helpers import ROOT, tmpdir

from atp.artifacts import ArtifactError, ArtifactStore, Status, create_archive, extract_archive, restore_complete_archive
from atp.config import Config, canonical_json, config_hash
from atp.eventlog import EventLog, JsonlCheckpoint
from atp.envinfo import storage_plan
from atp.integrity import atomic_write_json, read_json, sha256_file


class TestConfig(unittest.TestCase):
    def test_load_real_configs(self):
        cfg = Config.load(ROOT / "configs")
        self.assertEqual(cfg["selection"]["test"]["putnambench"], 43)
        self.assertEqual(cfg["selection"]["test"]["minif2f"], 100)
        self.assertIn("E1", cfg["lean_envs"]["candidates"])
        self.assertEqual(len(cfg["lean_envs"]["candidates"]["E1"]["commit"]), 40)

    def test_hash_stable_and_sensitive(self):
        a = {"x": 1, "y": [1, 2], "z": {"b": 2, "a": 1}}
        b = {"z": {"a": 1, "b": 2}, "y": [1, 2], "x": 1}
        self.assertEqual(config_hash(a), config_hash(b))
        self.assertNotEqual(config_hash(a), config_hash({**a, "x": 2}))
        self.assertEqual(canonical_json(a), canonical_json(b))

    def test_env_override(self):
        os.environ["ATP_DRIVE_ROOT"] = "/tmp/xyz"
        try:
            cfg = Config.load(ROOT / "configs")
            self.assertEqual(str(cfg.drive_root).replace("\\", "/"), "/tmp/xyz")
        finally:
            del os.environ["ATP_DRIVE_ROOT"]

    def test_invalid_selection_rejected(self):
        with self.assertRaises(ValueError):
            Config.load(ROOT / "configs", overrides={"selection": {"test": {"minif2f": -1}}})


class TestIntegrityAndArtifacts(unittest.TestCase):
    def test_atomic_json(self):
        d = tmpdir()
        atomic_write_json(d / "a.json", {"k": "ü"})
        self.assertEqual(read_json(d / "a.json"), {"k": "ü"})
        self.assertFalse(any(p.name.endswith(".tmp") for p in d.iterdir()))

    def test_lifecycle_partial_complete_corrupt(self):
        store = ArtifactStore(tmpdir())
        self.assertEqual(store.status("x"), Status.ABSENT)
        d = store.begin("x")
        (d / "payload.bin").write_bytes(b"hello")
        self.assertEqual(store.status("x"), Status.PARTIAL)       # interrupted before commit
        store.commit("x", metadata={"m": 1})
        self.assertEqual(store.status("x"), Status.COMPLETE)
        (d / "payload.bin").write_bytes(b"hellp")                  # same size, different content
        self.assertEqual(store.status("x", deep=True), Status.CORRUPT)
        with self.assertRaises(ArtifactError):
            restore_complete_archive(store, "x", "payload.bin", tmpdir())

    def test_payload_without_manifest_is_partial(self):
        store = ArtifactStore(tmpdir())
        (store.root / "y").mkdir(parents=True)
        (store.root / "y" / "f").write_text("data")
        self.assertEqual(store.status("y"), Status.PARTIAL)

    def test_refuse_overwrite_complete(self):
        store = ArtifactStore(tmpdir())
        d = store.begin("z"); (d / "f").write_text("1"); store.commit("z")
        with self.assertRaises(ArtifactError):
            store.begin("z")

    def test_archive_roundtrip_and_restore(self):
        base = tmpdir()
        src = base / "mathlib4"
        (src / ".lake" / "build").mkdir(parents=True)
        (src / ".lake" / "build" / "A.olean").write_bytes(os.urandom(2048))
        (src / "lean-toolchain").write_text("leanprover/lean4:v4.9.0\n")
        store = ArtifactStore(base / "store")
        d = store.begin("lean")
        create_archive([src], d / "mathlib4.tar.gz", base_dir=base)
        store.commit("lean")
        out = tmpdir()
        restore_complete_archive(store, "lean", "mathlib4.tar.gz", out)
        self.assertEqual(sha256_file(out / "mathlib4" / ".lake" / "build" / "A.olean"),
                         sha256_file(src / ".lake" / "build" / "A.olean"))

    def test_truncated_archive_rejected(self):
        base = tmpdir()
        (base / "s").mkdir(); (base / "s" / "f").write_bytes(os.urandom(4096))
        store = ArtifactStore(base / "store")
        d = store.begin("a")
        create_archive([base / "s"], d / "s.tar.gz", base_dir=base)
        store.commit("a")
        p = d / "s.tar.gz"
        data = p.read_bytes(); p.write_bytes(data[: len(data) // 2])
        self.assertEqual(store.status("a"), Status.CORRUPT)

    def test_storage_plan(self):
        gb = 2**30
        plan = storage_plan(3 * gb, {"small": 100, "big": 4 * gb})
        self.assertEqual(plan["persist"], ["small"])
        self.assertEqual(plan["skip"], ["big"])
        self.assertEqual(storage_plan(None, {"a": 1})["skip"], ["a"])


class TestEventLogRecovery(unittest.TestCase):
    def test_torn_line_skipped(self):
        p = tmpdir() / "ev.jsonl"
        log = EventLog(p)
        log.append("a", v=1); log.append("b", v=2)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write('{"ts": "x", "event": "c", "v": 3')   # simulated disconnect mid-write
        recs = list(log.read())
        self.assertEqual([r["event"] for r in recs], ["a", "b"])
        self.assertEqual(log.skipped, 1)

    def test_tampered_line_skipped(self):
        p = tmpdir() / "ev.jsonl"
        EventLog(p).append("a", v=1)
        txt = p.read_text(encoding="utf-8").replace('"v": 1', '"v": 9')
        p.write_text(txt, encoding="utf-8")
        log = EventLog(p)
        self.assertEqual(list(log.read()), [])

    def test_checkpoint_resume(self):
        p = tmpdir() / "ck.jsonl"
        ck = JsonlCheckpoint(p)
        ck.add("k1", status="OK"); ck.add("k2", status="ERR")
        ck2 = JsonlCheckpoint(p)          # new process after restart
        self.assertEqual(ck2.done(), {"k1", "k2"})
        self.assertEqual(ck2.records()["k2"]["status"], "ERR")


if __name__ == "__main__":
    unittest.main()
