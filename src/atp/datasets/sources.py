"""Download benchmark files pinned to exact commits and lock their checksums (trust on first use)."""
from __future__ import annotations

import datetime as _dt
import urllib.request
from pathlib import Path

from ..integrity import atomic_write_bytes, atomic_write_json, read_json, sha256_bytes, sha256_file


class SourceError(RuntimeError):
    pass


def raw_url(src: dict) -> str:
    return f"https://raw.githubusercontent.com/{src['repo']}/{src['commit']}/{src['path']}"


def fetch_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "atp-research-client"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (fixed https URLs from config)
        return r.read()


def acquire(sources: dict, dest_dir: str | Path, lock_path: str | Path, keys: list[str] | None = None,
            fetch=fetch_bytes) -> dict:
    """Fetch each GitHub-hosted source into dest_dir/<key>/<basename> and verify against the lock file.

    * If the lock has no entry for a source, its SHA-256 is recorded (first use).
    * If the lock has an entry, the downloaded bytes must match it exactly, otherwise SourceError.
    * An already-present local file that matches the lock is not downloaded again.
    """
    dest_dir, lock_path = Path(dest_dir), Path(lock_path)
    lock = read_json(lock_path) if lock_path.exists() else {}
    report = {}
    for key, src in sources.items():
        if keys and key not in keys:
            continue
        if "repo" not in src:  # e.g. Hugging Face sources handled elsewhere
            continue
        url = raw_url(src)
        out = dest_dir / key / Path(src["path"]).name
        locked = lock.get(key)
        if out.exists() and locked and sha256_file(out) == locked["sha256"]:
            report[key] = {"path": str(out), "sha256": locked["sha256"], "status": "cached"}
            continue
        data = fetch(url)
        digest = sha256_bytes(data)
        if locked and locked["sha256"] != digest:
            raise SourceError(f"Checksum mismatch for {key}: locked {locked['sha256']}, downloaded {digest} ({url})")
        atomic_write_bytes(out, data)
        if not locked:
            lock[key] = {"url": url, "repo": src["repo"], "commit": src["commit"], "path": src["path"],
                         "sha256": digest, "bytes": len(data),
                         "locked_utc": _dt.datetime.utcnow().isoformat() + "Z"}
        report[key] = {"path": str(out), "sha256": digest, "status": "downloaded" if locked else "downloaded+locked"}
    atomic_write_json(lock_path, lock)
    return report
