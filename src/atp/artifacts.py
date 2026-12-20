"""Persistent artifact store with explicit PARTIAL / COMPLETE states and checksum validation.

Layout of one artifact `<root>/<name>/`:
    PARTIAL            marker written when work starts; removed only by commit()
    <payload files>    arbitrary files (e.g. an archive, a JSONL corpus)
    MANIFEST.json      written LAST, atomically; lists every payload file with size and SHA-256

Status rules (see status()):
    ABSENT    directory missing or empty
    PARTIAL   PARTIAL marker present, or payload present without a manifest
    CORRUPT   manifest present but a file is missing / size or checksum mismatch
    COMPLETE  manifest present, no PARTIAL marker, all files validate

Only COMPLETE artifacts are ever restored or used. Archives that fail validation are never extracted.
"""
from __future__ import annotations

import datetime as _dt
import importlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from enum import Enum
from pathlib import Path
from typing import Iterable

from .integrity import atomic_write_json, read_json, sha256_file

MANIFEST = "MANIFEST.json"
PARTIAL = "PARTIAL"


class Status(str, Enum):
    ABSENT = "ABSENT"
    PARTIAL = "PARTIAL"
    CORRUPT = "CORRUPT"
    COMPLETE = "COMPLETE"


class ArtifactError(RuntimeError):
    pass


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, name: str) -> Path:
        return self.root / name

    # ------------------------------------------------------------------ status
    def status(self, name: str, deep: bool = True) -> Status:
        d = self.path(name)
        if not d.exists() or not any(d.iterdir()):
            return Status.ABSENT
        if (d / PARTIAL).exists():
            return Status.PARTIAL
        if not (d / MANIFEST).exists():
            return Status.PARTIAL
        ok, _problems = self.validate(name, deep=deep)
        return Status.COMPLETE if ok else Status.CORRUPT

    def validate(self, name: str, deep: bool = True) -> tuple[bool, list[str]]:
        d = self.path(name)
        problems: list[str] = []
        try:
            man = read_json(d / MANIFEST)
        except Exception as exc:  # noqa: BLE001
            return False, [f"unreadable manifest: {exc}"]
        for rel, meta in man.get("files", {}).items():
            fp = d / rel
            if not fp.exists():
                problems.append(f"missing file {rel}")
                continue
            size = fp.stat().st_size
            if size != meta["size"]:
                problems.append(f"size mismatch {rel}: {size} != {meta['size']}")
                continue
            if deep and sha256_file(fp) != meta["sha256"]:
                problems.append(f"checksum mismatch {rel}")
        return (not problems), problems

    def manifest(self, name: str) -> dict:
        return read_json(self.path(name) / MANIFEST)

    # --------------------------------------------------------------- lifecycle
    def begin(self, name: str, overwrite_partial: bool = True) -> Path:
        """Mark an artifact as in progress. Refuses to touch a COMPLETE artifact."""
        st = self.status(name, deep=False)
        d = self.path(name)
        if st == Status.COMPLETE:
            raise ArtifactError(f"Artifact {name} is already COMPLETE; call invalidate() first to rebuild it")
        if st in (Status.PARTIAL, Status.CORRUPT) and overwrite_partial:
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
        (d / PARTIAL).write_text(_dt.datetime.utcnow().isoformat() + "Z\n", encoding="utf-8")
        return d

    def commit(self, name: str, metadata: dict | None = None) -> dict:
        """Hash all payload files, write the manifest atomically, then remove the PARTIAL marker."""
        d = self.path(name)
        if not (d / PARTIAL).exists():
            raise ArtifactError(f"commit() without begin() for artifact {name}")
        files = {}
        for fp in sorted(d.rglob("*")):
            if fp.is_file() and fp.name not in (MANIFEST, PARTIAL) and not fp.name.endswith(".tmp"):
                rel = fp.relative_to(d).as_posix()
                files[rel] = {"size": fp.stat().st_size, "sha256": sha256_file(fp)}
        if not files:
            raise ArtifactError(f"Artifact {name} has no payload files")
        man = {
            "name": name,
            "created_utc": _dt.datetime.utcnow().isoformat() + "Z",
            "files": files,
            "total_bytes": sum(f["size"] for f in files.values()),
            "metadata": metadata or {},
        }
        atomic_write_json(d / MANIFEST, man)
        (d / PARTIAL).unlink()
        ok, problems = self.validate(name)
        if not ok:
            raise ArtifactError(f"Artifact {name} failed validation right after commit: {problems}")
        return man

    def invalidate(self, name: str) -> None:
        d = self.path(name)
        if d.exists():
            shutil.rmtree(d)

    def list(self) -> dict[str, Status]:
        if not self.root.exists():
            return {}
        return {p.name: self.status(p.name, deep=False) for p in sorted(self.root.iterdir()) if p.is_dir()}

    def usage_bytes(self) -> dict[str, int]:
        out = {}
        if self.root.exists():
            for p in sorted(self.root.iterdir()):
                if p.is_dir():
                    out[p.name] = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return out


# ------------------------------------------------------------------ archiving
def _have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def create_archive(src_dirs: Iterable[str | Path], archive_path: str | Path, base_dir: str | Path) -> Path:
    """Create a tar archive of `src_dirs` (relative to `base_dir`). Uses zstd if available, else gzip."""
    archive_path = Path(archive_path)
    base_dir = Path(base_dir)
    rels = [str(Path(s).resolve().relative_to(base_dir.resolve())) for s in src_dirs]
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.suffix == ".zst":
        if not _have("zstd"):
            raise ArtifactError("zstd not installed; use a .tar.gz archive name or `apt-get install zstd`")
        cmd = ["tar", "-I", "zstd -T0 -3", "-cf", str(archive_path), "-C", str(base_dir), *rels]
        subprocess.run(cmd, check=True)
    else:
        with tarfile.open(archive_path, "w:gz", compresslevel=1) as tf:
            for r in rels:
                tf.add(base_dir / r, arcname=r)
    return archive_path


def _safe_members(tf: tarfile.TarFile, dest: Path):
    dest = dest.resolve()
    for m in tf.getmembers():
        target = (dest / m.name).resolve()
        if not str(target).startswith(str(dest)):
            raise ArtifactError(f"Unsafe path in archive: {m.name}")
        yield m


def zstd_method(install: bool = True) -> tuple[str | None, list[str]]:
    """How .zst archives can be read here: "binary" (zstd), "module" (Python `zstandard`) or None, plus a log.

    A fresh Colab runtime has no `zstd` program. It is installed if possible; the Python module is the fallback."""
    log = []
    if _have("zstd"):
        return "binary", log
    log.append("zstd program not found")
    if install and _have("apt-get"):
        for cmd in (["apt-get", "-qq", "install", "-y", "zstd"], ["apt-get", "-qq", "update"],
                    ["apt-get", "-qq", "install", "-y", "zstd"]):
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=300,
                                   env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"})
                log.append(f"{' '.join(cmd)}: exit {r.returncode} {(r.stderr or r.stdout)[-300:] if r.returncode else ''}".strip())
            except (OSError, subprocess.TimeoutExpired) as exc:
                log.append(f"{' '.join(cmd)}: {type(exc).__name__}: {exc}")
            if _have("zstd"):
                return "binary", log
    for attempt in range(2):
        try:
            importlib.import_module("zstandard")
            return "module", log
        except ImportError:
            log.append("Python module zstandard not found")
        if attempt or not install:
            break
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "zstandard"], capture_output=True, text=True)
        log.append(f"pip install zstandard: exit {r.returncode} {r.stderr[-300:] if r.returncode else ''}".strip())
        importlib.invalidate_caches()
    return None, log


def _untar_zst(archive: Path, dest: Path, method: str) -> None:
    """Extract with tar; on failure raise ArtifactError with the real error output of tar and zstd."""
    if method == "binary":
        r = subprocess.run(["tar", "-I", "zstd -d -T0", "-xf", str(archive), "-C", str(dest)], capture_output=True)
        code, err = r.returncode, r.stderr
    else:
        import zstandard
        with open(archive, "rb") as src, tempfile.TemporaryFile() as errf:
            p = subprocess.Popen(["tar", "-xf", "-", "-C", str(dest)], stdin=subprocess.PIPE, stderr=errf)
            failure = b""
            try:
                d = zstandard.ZstdDecompressor().decompressobj()
                for block in iter(lambda: src.read(1 << 20), b""):
                    while block:
                        if d.eof:                                   # a file may hold several frames
                            d = zstandard.ZstdDecompressor().decompressobj()
                        p.stdin.write(d.decompress(block))
                        block = d.unused_data if d.eof else b""
                if not d.eof:
                    failure = b"zstd stream ends before its last frame is complete\n"
            except (zstandard.ZstdError, OSError) as exc:
                failure = f"{type(exc).__name__}: {exc}\n".encode()
            finally:
                try:
                    p.stdin.close()
                except OSError:
                    pass
            code = p.wait()
            errf.seek(0)
            code, err = code or (1 if failure else 0), failure + errf.read()
    if code:
        raise ArtifactError(f"Extraction of {archive.name} failed (method {method}, exit {code}).\n"
                            f"Error output: {err.decode('utf-8', 'replace').strip()[-2000:] or '(none)'}")


def extract_archive(archive_path: str | Path, dest_dir: str | Path) -> None:
    archive_path = Path(archive_path)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.name.endswith(".zst"):
        method, log = zstd_method()
        if method is None:
            raise ArtifactError("Cannot read .zst archives in this runtime; the archive itself was not touched. Tried: "
                                + "; ".join(log))
        try:
            _untar_zst(archive_path, dest_dir, method)
        except ArtifactError as exc:
            free = shutil.disk_usage(dest_dir).free / 2**30
            raise ArtifactError(f"{exc}\nArchive size: {archive_path.stat().st_size:,} bytes; free local disk: {free:.1f} GB; "
                                f"tools: {log or 'zstd present'}") from exc
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(dest_dir, members=list(_safe_members(tf, dest_dir)))


def restore_complete_archive(store: ArtifactStore, name: str, archive_file: str, dest_dir: str | Path) -> dict:
    """Extract an archive only if the artifact is COMPLETE and validates (deep checksum)."""
    st = store.status(name, deep=True)
    if st != Status.COMPLETE:
        raise ArtifactError(f"Refusing to restore artifact {name}: status {st.value}")
    extract_archive(store.path(name) / archive_file, dest_dir)
    return store.manifest(name)
