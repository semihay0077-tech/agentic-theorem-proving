"""Crash-safe result store on Google Drive.

Records are buffered, then written as new immutable part files (`part-*.jsonl.gz`, temp file + rename, a checksum per
line). Nothing is ever appended to a large Drive file. A disconnect loses at most the last unflushed interval; on resume,
finished episodes are skipped and unfinished ones replay their model calls from the call cache without generating."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path

from ..config import canonical_json
from ..model.interfaces import GenerationResult


def _crc(o) -> str:
    return hashlib.sha256(canonical_json(o).encode("utf-8")).hexdigest()[:12]


class PartStore:
    def __init__(self, root: str | Path, flush_seconds: float = 60.0):
        self.root, self.flush_seconds = Path(root), flush_seconds
        self.root.mkdir(parents=True, exist_ok=True)
        self._buf: list[dict] = []
        self._lock, self._io = threading.Lock(), threading.Lock()
        self._last = time.monotonic()
        self.skipped = 0

    def read(self) -> list[dict]:
        out, self.skipped = [], 0
        for p in sorted(self.root.glob("part-*.jsonl.gz")):
            try:
                with gzip.open(p, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            rec = json.loads(line)
                            if _crc(rec["d"]) == rec["c"]:
                                out.append(rec["d"])
                                continue
                        except (json.JSONDecodeError, KeyError, TypeError):
                            pass
                        self.skipped += 1
            except (OSError, EOFError, UnicodeDecodeError):
                self.skipped += 1
        return out

    def add(self, rec: dict) -> None:
        with self._lock:
            self._buf.append(json.loads(json.dumps(rec, ensure_ascii=False, default=str)))
            due = time.monotonic() - self._last >= self.flush_seconds
        if due:
            self.flush()

    def flush(self) -> None:
        with self._io:
            with self._lock:
                buf, self._buf = self._buf, []
                self._last = time.monotonic()
            if not buf:
                return
            name = f"part-{time.time_ns()}-{uuid.uuid4().hex[:6]}.jsonl.gz"
            tmp = self.root / f"tmp-{name}"
            try:
                with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=5) as fh:
                    for d in buf:
                        fh.write(json.dumps({"d": d, "c": _crc(d)}, ensure_ascii=False) + "\n")
                os.replace(tmp, self.root / name)
            except OSError:
                with self._lock:
                    self._buf = buf + self._buf            # keep the records; the next flush tries again
                raise


class CachedGenerator:
    """Wraps a backend: identical calls (prompt, seed, sampling, backend) are generated once, ever.

    Calls are shared between systems (e.g. the first attempt) and replayed on resume. Reuse is exact: either the same
    token limit, or a cached output that ended by itself within the requested limit. Reused tokens are charged to the
    episode's budget like new ones."""

    def __init__(self, backend, root: str | Path, flush_seconds: float = 60.0):
        self.backend, self.desc = backend, backend.describe()
        self.fp = _crc(self.desc)
        self.store = PartStore(Path(root) / self.fp, flush_seconds)
        self.mem: dict[str, list[dict]] = {}
        for d in self.store.read():
            self.mem.setdefault(d["key"], []).append(d)
        self._lock, self._busy, self._n_in = threading.Lock(), {}, {}
        self.new_tokens = self.new_calls = self.hits = 0

    name = property(lambda self: self.backend.name)

    def describe(self) -> dict:
        return self.desc

    def count_tokens(self, messages) -> int:
        k = _crc(messages)
        if k not in self._n_in:
            self._n_in[k] = self.backend.count_tokens(messages)
        return self._n_in[k]

    def _find(self, key: str, limit: int) -> dict | None:
        for d in self.mem.get(key, []):
            if d["limit"] == limit or (d["finish"] == "stop" and d["n_out"] <= limit):
                return d
        return None

    def generate(self, requests) -> list[GenerationResult]:
        return [self._one(r) for r in requests]

    def _one(self, r) -> GenerationResult:
        s = r.sampling
        key = hashlib.sha256(f"{r.prompt_hash()}|{r.seed}|{s.temperature}|{s.top_p}|{s.top_k}".encode()).hexdigest()[:24]
        while True:
            with self._lock:
                d = self._find(key, r.max_new_tokens)
                if d:
                    self.hits += 1
                    return GenerationResult(r.request_id, d["text"], list(range(d["n_out"])), d["n_in"], d["finish"],
                                            d["seconds"], self.name, {"cached": True, "key": key})
                ev = self._busy.get(key)
                if ev is None:
                    self._busy[key] = ev = threading.Event()
                    break
            ev.wait()                                       # the same call is being generated by another episode
        try:
            g = self.backend.generate([r])[0]
            d = {"key": key, "limit": r.max_new_tokens, "n_out": g.generated_tokens, "n_in": g.input_tokens,
                 "finish": g.finish_reason, "seconds": round(g.gpu_seconds, 2), "text": g.text, "rid": r.request_id,
                 "seed": r.seed, "utc": time.time()}
            with self._lock:
                self.mem.setdefault(key, []).append(d)
                self.new_tokens += g.generated_tokens
                self.new_calls += 1
            self.store.add(d)
            g.meta["key"] = key
            return g
        finally:
            with self._lock:
                self._busy.pop(key, None)
            ev.set()
