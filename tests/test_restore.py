"""Restoring the Mathlib archive in a runtime without the `zstd` program, and recovery after a failed finalization."""
import shutil
import tarfile
import unittest
from unittest import mock

from tests.helpers import tmpdir

from atp import artifacts as A
from atp.artifacts import ArtifactError, ArtifactStore
from atp.lean import snapshots as SN

try:
    import zstandard
except ImportError:
    zstandard = None


class TestRestore(unittest.TestCase):
    def setUp(self):
        self.base = tmpdir()
        src = self.base / "src" / "mathlib4" / ".lake"
        src.mkdir(parents=True)
        (src / "x.olean").write_bytes(b"olean" * 50000)
        self.tar = self.base / "m.tar"
        with tarfile.open(self.tar, "w") as tf:
            tf.add(self.base / "src" / "mathlib4", arcname="mathlib4")
        self.store = ArtifactStore(self.base / "drive")
        self.snaps = SN.BuildSnapshots(self.store, "E1", self.base / "tmp", free_space=lambda p: 10**12)

    def put(self, data: bytes):
        d = self.store.begin("lean_E1_final")
        (d / "mathlib4.tar.zst").write_bytes(data)
        self.store.commit("lean_E1_final", metadata={})

    @unittest.skipIf(zstandard is None or not shutil.which("tar"), "needs tar and the zstandard module")
    def test_without_zstd_program(self):
        self.put(zstandard.ZstdCompressor().compress(self.tar.read_bytes()))
        with mock.patch.object(A, "_have", lambda c: False):                 # fresh runtime, apt not available either
            r = self.snaps.restore(self.base / "out")
        self.assertTrue(r["final"])
        self.assertEqual((self.base / "out/mathlib4/.lake/x.olean").stat().st_size, 250000)
        self.assertEqual(list((self.base / "tmp").iterdir()), [])
        self.assertFalse((self.base / "out/.restore_tmp").exists())

    @unittest.skipIf(zstandard is None or not shutil.which("tar"), "needs tar and the zstandard module")
    def test_truncated_archive_reports_the_real_error(self):
        self.put(zstandard.ZstdCompressor().compress(self.tar.read_bytes())[:-40])
        with mock.patch.object(A, "_have", lambda c: False), self.assertRaises(ArtifactError) as e:
            self.snaps.restore(self.base / "out")
        self.assertIn("Error output:", str(e.exception))
        self.assertFalse((self.base / "out/mathlib4").exists())
        self.assertEqual(self.store.status("lean_E1_final").value, "COMPLETE")   # the Drive archive is never touched

    def test_no_decompressor_is_explained(self):
        self.put(b"x")
        with mock.patch.object(A, "zstd_method", lambda: (None, ["apt-get: exit 100"])), self.assertRaises(ArtifactError) as e:
            self.snaps.restore(self.base / "out")
        self.assertIn("apt-get: exit 100", str(e.exception))

    def test_temporary_read_error_is_retried(self):
        self.put(b"payload")
        real, n = SN.copy_with_sha256, []

        def flaky(a, b):
            n.append(1)
            return "bad" if len(n) == 1 else real(a, b)
        with mock.patch.object(SN, "copy_with_sha256", flaky), mock.patch.object(SN, "extract_archive", lambda a, d: (d / "mathlib4").mkdir(parents=True)):
            self.assertTrue(self.snaps.restore(self.base / "out")["final"])
        self.assertEqual(len(n), 2)

    def test_failed_restore_never_starts_a_build(self):
        from atp import pipeline
        from tests.test_pipeline_dryrun import make_ws
        ws = make_ws(tmpdir())
        d = ws.artifacts.begin("lean_E1_final")
        (d / "mathlib4.tar.zst").write_bytes(b"abc")
        ws.artifacts.commit("lean_E1_final", metadata={})
        (d / "mathlib4.tar.zst").write_bytes(b"abX")                             # damaged on Drive
        with mock.patch.object(pipeline.tc, "install_elan", lambda *a: "elan"), \
                mock.patch.object(pipeline.tc, "clone_at_commit", side_effect=AssertionError("must not clone")), \
                self.assertRaises(pipeline.StepError) as e:
            pipeline.step_lean_setup(ws, "E1")
        self.assertIn("Nothing was rebuilt", str(e.exception))


if __name__ == "__main__":
    unittest.main()
