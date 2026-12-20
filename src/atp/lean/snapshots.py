"""Transactional, versioned persistence of a (partial or complete) Lean/Mathlib build on Google Drive.

Artifacts (in the ArtifactStore on Drive):
    lean_<env>_snap_<NNNN>   snapshot of an unfinished build (monotonically increasing sequence number)
    lean_<env>_final         the completed build

Replacement protocol (save):
  1. Create the archive on LOCAL disk in a temporary file (an interrupted archive creation never touches Drive).
  2. Check that Drive has room for the new archive while the previous snapshot still exists
     (peak Drive usage = previous snapshot + new archive + margin).
  3. Upload into a NEW artifact name (begin -> copy to *.part -> rename -> commit, which re-hashes the Drive copy
     and must equal the local hash). Any failure invalidates only the new artifact.
  4. Only after a successful commit are older snapshots (and leftover PARTIAL/CORRUPT ones) deleted.
     A committed final build removes all snapshots.
The last valid snapshot therefore always survives until its replacement is COMPLETE and checksum-verified.

Peak temporary storage: local disk = build directory + one archive; Drive = previous valid snapshot + new archive.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import Callable

from ..artifacts import ArtifactStore, Status, create_archive, extract_archive
from ..integrity import sha256_file

DRIVE_MARGIN = 512 * 2**20


class SnapshotError(RuntimeError):
    pass


def copy_with_sha256(src: Path, dst: Path) -> str:
    h = hashlib.sha256()
    with open(src, "rb") as a, open(dst, "wb") as b:
        for block in iter(lambda: a.read(8 << 20), b""):
            h.update(block)
            b.write(block)
    return h.hexdigest()


def _default_free(path: Path) -> int | None:
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return None


class BuildSnapshots:
    def __init__(self, store: ArtifactStore, env_key: str, local_tmp: str | Path,
                 free_space: Callable[[Path], int | None] = _default_free,
                 copy: Callable[[str, str], object] = shutil.copyfile, log=None):
        self.store, self.env = store, env_key
        self.local_tmp = Path(local_tmp)
        self.free_space, self._copy, self.log = free_space, copy, log
        self.final_name = f"lean_{env_key}_final"
        self._rx = re.compile(rf"^lean_{re.escape(env_key)}_snap_(\d{{4}})$")

    # ----------------------------------------------------------------- inspection
    def snapshot_names(self) -> list[tuple[int, str]]:
        if not self.store.root.exists():
            return []
        out = []
        for p in self.store.root.iterdir():
            m = self._rx.match(p.name)
            if m and p.is_dir():
                out.append((int(m.group(1)), p.name))
        return sorted(out)

    def describe(self) -> dict:
        return {"final": self.store.status(self.final_name, deep=False).value,
                "snapshots": {n: self.store.status(n, deep=False).value for _, n in self.snapshot_names()}}

    def has_final(self, deep: bool = True) -> bool:
        return self.store.status(self.final_name, deep=deep) == Status.COMPLETE

    def latest_snapshot_meta(self) -> dict | None:
        for _, name in reversed(self.snapshot_names()):
            if self.store.status(name, deep=False) == Status.COMPLETE:
                return self.store.manifest(name)["metadata"]
        return None

    # ----------------------------------------------------------------- save
    def save(self, build_dir: str | Path, meta: dict, final: bool = False) -> dict:
        build_dir = Path(build_dir)
        if final and self.has_final(deep=False):
            return {"result": "already_final", "name": self.final_name}
        seqs = [s for s, _ in self.snapshot_names()]
        name = self.final_name if final else f"lean_{self.env}_snap_{(max(seqs) + 1 if seqs else 1):04d}"
        use_zstd = shutil.which("zstd") is not None
        arc_name = "mathlib4.tar.zst" if use_zstd else "mathlib4.tar.gz"
        self.local_tmp.mkdir(parents=True, exist_ok=True)
        # The archive is staged on LOCAL disk; tar picks the compression from the suffix.
        staging = self.local_tmp / f"{name}_{arc_name}"
        try:
            if staging.exists():
                staging.unlink()
            # 1) archive locally
            create_archive([build_dir], staging, base_dir=build_dir.parent)
            local_sha, size = sha256_file(staging), staging.stat().st_size
            # 2) storage check (the previous snapshot still occupies Drive space at this point)
            free = self.free_space(self.store.root)
            if free is None or free < size + DRIVE_MARGIN:
                return {"result": "skipped_insufficient_storage", "needed_bytes": size + DRIVE_MARGIN,
                        "free_bytes": free, "previous_kept": True}
            # 3) transactional upload into a NEW artifact
            d = self.store.begin(name)
            try:
                part = d / (arc_name + ".part")
                self._copy(str(staging), str(part))
                os.replace(part, d / arc_name)
                man = self.store.commit(name, metadata={**meta, "archive_sha256": local_sha, "final": final})
                if man["files"][arc_name]["sha256"] != local_sha:
                    raise SnapshotError("Drive copy checksum differs from the local archive")
            except BaseException as exc:
                self.store.invalidate(name)  # remove ONLY the new, unfinished artifact
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                return {"result": "failed", "error": f"{type(exc).__name__}: {exc}", "previous_kept": True}
        finally:
            if staging.exists():
                staging.unlink()
        # 4) cleanup only after a successful commit
        removed = []
        for _, old in self.snapshot_names():
            if old != name:
                self.store.invalidate(old)
                removed.append(old)
        return {"result": "saved", "name": name, "bytes": size, "sha256": local_sha, "removed": removed}

    # ----------------------------------------------------------------- restore
    def restore(self, dest_parent: str | Path, dirname: str = "mathlib4") -> dict:
        """Extract the newest valid build (final first, then snapshots newest->oldest).

        Invalid (PARTIAL/CORRUPT) artifacts are skipped, never extracted, and reported.
        The archive is copied to local disk once while its checksum is computed (a mismatch is retried, because the Drive
        mount can fail temporarily), and extracted from there into a temporary directory that is moved into place only
        when complete. Extraction problems raise an error; they never mark the archive as invalid.
        """
        dest_parent = Path(dest_parent)
        skipped = []
        candidates = [self.final_name] + [n for _, n in reversed(self.snapshot_names())]
        for name in candidates:
            st = self.store.status(name, deep=False)
            if st == Status.ABSENT:
                continue
            if st != Status.COMPLETE:
                skipped.append({"name": name, "status": st.value})
                continue
            man = self.store.manifest(name)
            arc = next(iter(man["files"]))
            free, need = self.free_space(dest_parent if dest_parent.exists() else Path.home()), man["files"][arc]["size"] * 9
            if free is not None and free < need:
                raise SnapshotError(f"Not enough local disk to restore {name}: {free / 2**30:.1f} GB free, about "
                                    f"{need / 2**30:.1f} GB needed (estimate).")
            self.local_tmp.mkdir(parents=True, exist_ok=True)
            local = self.local_tmp / f"restore_{arc}"
            ok = any(copy_with_sha256(self.store.path(name) / arc, local) == man["files"][arc]["sha256"] for _ in range(2))
            if not ok:
                local.unlink(missing_ok=True)
                skipped.append({"name": name, "status": Status.CORRUPT.value, "detail": "checksum mismatch in two reads"})
                continue
            tmp = dest_parent / ".restore_tmp"
            if tmp.exists():
                shutil.rmtree(tmp)
            try:
                extract_archive(local, tmp)
            finally:
                local.unlink(missing_ok=True)
            if not (tmp / dirname).exists():
                shutil.rmtree(tmp)
                skipped.append({"name": name, "status": "archive_missing_build_dir"})
                continue
            target = dest_parent / dirname
            if target.exists():
                shutil.rmtree(target)
            os.replace(tmp / dirname, target)
            shutil.rmtree(tmp, ignore_errors=True)
            return {"restored": name, "final": name == self.final_name, "metadata": man["metadata"],
                    "skipped_invalid": skipped}
        return {"restored": None, "skipped_invalid": skipped}
