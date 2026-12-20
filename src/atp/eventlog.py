"""Structured logging: human-readable log file + append-only JSONL event log with per-line checksums.

Each JSONL line is `{"ts":..., "event":..., ..., "_crc":<sha256[:12] of the line without _crc>}`.
A torn final line (e.g. after a Colab disconnect) fails JSON parsing or the checksum and is skipped on
read, so a resumed process never trusts a half-written record.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Iterator

from .config import canonical_json


def setup_logging(log_dir: str | Path | None = None, name: str = "atp", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / f"{name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def _crc(record: dict) -> str:
    return hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()[:12]


class EventLog:
    """Append-only JSONL log that is safe against torn writes.

    Before the first append in a process (and defensively before every append) the file is checked: if it
    does not end with a newline, the trailing fragment is a torn record from an interrupted write. It is moved
    to `<name>.torn` (kept for diagnostics) and the file is truncated back to the last complete line, so a new
    record can never be concatenated onto the fragment.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.recovered_fragments = 0
        self.recover()

    @property
    def torn_path(self) -> Path:
        return self.path.with_name(self.path.name + ".torn")

    def recover(self) -> int:
        """Truncate a torn final line (moving it to <name>.torn). Returns the number of bytes removed."""
        if not self.path.exists():
            return 0
        size = self.path.stat().st_size
        if size == 0:
            return 0
        with open(self.path, "rb+") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) == b"\n":
                return 0
            # find the last newline
            pos, chunk = size, 65536
            last_nl = -1
            while pos > 0 and last_nl < 0:
                start = max(0, pos - chunk)
                fh.seek(start)
                data = fh.read(pos - start)
                idx = data.rfind(b"\n")
                if idx >= 0:
                    last_nl = start + idx
                pos = start
            keep = last_nl + 1  # 0 when the file has no complete line at all
            fh.seek(keep)
            fragment = fh.read()
            with open(self.torn_path, "ab") as tf:
                tf.write(fragment + b"\n")
                tf.flush()
                os.fsync(tf.fileno())
            fh.truncate(keep)
            fh.flush()
            os.fsync(fh.fileno())
        self.recovered_fragments += 1
        return size - keep

    def append(self, event: str, **fields) -> dict:
        rec = {"ts": _dt.datetime.utcnow().isoformat() + "Z", "event": event, **fields}
        rec["_crc"] = _crc(rec)
        line = json.dumps(rec, ensure_ascii=False, default=str)
        self.recover()  # cheap (reads one byte) unless a torn line exists
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return rec

    def read(self) -> Iterator[dict]:
        """Yield valid records; silently skip torn or corrupted lines (counted in `self.skipped`)."""
        self.skipped = 0
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    crc = rec.pop("_crc")
                except (json.JSONDecodeError, KeyError, AttributeError):
                    self.skipped += 1
                    continue
                if _crc(rec) != crc:
                    self.skipped += 1
                    continue
                yield rec


class JsonlCheckpoint:
    """Keyed, resumable result store for long loops (e.g. compile audits).

    `done()` returns the set of keys already completed; `add(key, record)` appends one record.
    Uses the same checksummed line format as EventLog.
    """

    def __init__(self, path: str | Path, key_field: str = "key"):
        self.log = EventLog(path)
        self.key_field = key_field

    def records(self) -> dict[str, dict]:
        out = {}
        for rec in self.log.read():
            if rec.get("event") == "result":
                out[rec[self.key_field]] = rec
        return out

    def done(self) -> set[str]:
        return set(self.records())

    def add(self, key: str, **fields) -> dict:
        return self.log.append("result", **{self.key_field: key}, **fields)
