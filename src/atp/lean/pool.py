"""Persistent REPL workers that keep one `import Mathlib` and one environment per problem header."""
from __future__ import annotations

import queue
import threading
from contextlib import contextmanager

from .messages import LeanResponse
from .repl import LeanRepl, ReplError

BASE_HEADER = "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0"


def header_opens(header: str) -> str:
    """The part of a benchmark header after the common import/option lines (its `open` line)."""
    h = header.strip()
    if not h.startswith(BASE_HEADER):
        raise ValueError(f"Unexpected header: {header[:120]!r}")
    rest = h[len(BASE_HEADER):].strip()
    if any(not ln.startswith("open ") for ln in rest.splitlines()):
        raise ValueError(f"Only `open` lines may follow the common header: {rest!r}")
    return rest


class HeaderRepl(LeanRepl):
    """`check(code, timeout, header)`: imports Mathlib once; each distinct `open` line gets its own environment."""

    def __init__(self, workdir, recycle_after: int = 200, **kw):
        kw.setdefault("header", BASE_HEADER)
        super().__init__(workdir, **kw)
        self.recycle_after, self._n, self._envs = recycle_after, 0, {}

    def start(self) -> None:
        self._envs, self._n = {}, 0
        super().start()

    def check(self, code: str, timeout: float, header: str | None = None) -> LeanResponse:
        opens = header_opens(header) if header else ""
        try:
            if self.proc is None or self.proc.poll() is not None:
                self.start()
            elif self._n >= self.recycle_after:      # every command keeps its environment: bound the memory
                self.restart()
            env = self.header_env
            if opens:
                if opens not in self._envs:
                    r = self.send({"cmd": opens, "env": self.header_env}, 60)
                    if r.env is None or r.errors or r.timeout or r.failure:
                        raise ReplError(f"`{opens}` was not accepted: {r.failure or [m.data for m in r.errors]}")
                    self._envs[opens] = r.env
                env = self._envs[opens]
            self._n += 1
            payload = {"cmd": code}
            if env is not None:
                payload["env"] = env
            resp = self.send(payload, timeout)
        except ReplError as exc:
            resp = LeanResponse(failure=str(exc))
        if resp.timeout or self.proc is None or self.proc.poll() is not None or (resp.failure and "EOF" in resp.failure):
            self.close()                             # restarted lazily by the next check
        return resp


class ReplPool:
    """Fixed number of workers shared by many episode threads."""

    def __init__(self, factory, size: int):
        self.size = size
        self.workers = [factory() for _ in range(size)]
        self._q: queue.Queue = queue.Queue()
        for w in self.workers:
            self._q.put(w)

    @contextmanager
    def worker(self):
        w = self._q.get()
        try:
            yield w
        finally:
            self._q.put(w)

    def check(self, code: str, timeout: float, header: str | None = None) -> LeanResponse:
        with self.worker() as w:
            return w.check(code, timeout, header)

    def warm_up(self) -> None:
        self.workers[0].start()               # alone first: raises its real error, and lake can finish any check it needs
        ts = [threading.Thread(target=w.start) for w in self.workers[1:]]
        [t.start() for t in ts]
        [t.join() for t in ts]
        if any(w.proc is None for w in self.workers):
            raise ReplError("At least one Lean worker did not start (often out of memory: use fewer workers).")

    def close(self) -> None:
        for w in self.workers:
            w.close()
