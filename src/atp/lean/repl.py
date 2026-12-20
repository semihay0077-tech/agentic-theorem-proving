"""Minimal driver for the Lean REPL (JSON over stdin/stdout, blank-line separated).

Protocol: send `{"cmd": "...", "env": N}` followed by a blank line; the REPL answers with one JSON object
followed by a blank line. The header (`import Mathlib ...`) is elaborated once without `env`; later commands
reuse its environment id.

Output buffering (hotfix 1): the pinned REPL (xinhjBrant/repl @ 3334a97 and @ c6199a8) answers with
`IO.println` and never flushes stdout. On a pipe, C stdio is block-buffered, so a reply stays inside the REPL
until it exits and an interactive client waits forever. stdout is therefore attached to a pseudo-terminal,
which makes stdio line-buffered. stdin stays a pipe (a terminal in canonical mode would cut lines at 4096
bytes). stderr goes to a separate file so that it cannot corrupt the JSON framing.

Three time limits are kept apart:
    startup_timeout  the REPL process answers a trivial command (launch and communication)
    import_timeout   the header (`import Mathlib`) is elaborated
    check(timeout=)  one statement or proof
"""
from __future__ import annotations

import codecs
import json
import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .messages import LeanResponse


class ReplError(RuntimeError):
    pass


class ReplStartupTimeout(ReplError):
    """The REPL process did not answer a trivial command: launch or communication problem."""


class ReplImportTimeout(ReplError):
    """The REPL answers, but the header import did not finish in time: slow import."""


class LeanRepl:
    def __init__(self, workdir: str | Path, cmd: list[str] | None = None, header: str | None = None,
                 import_timeout: float = 900.0, env: dict | None = None, startup_timeout: float = 300.0,
                 use_pty: bool | None = None):
        self.workdir = Path(workdir)
        lake = os.path.expanduser("~/.elan/bin/lake")
        self.cmd = cmd or [lake if os.path.exists(lake) else "lake", "exe", "repl"]
        self.header = header
        self.import_timeout = import_timeout
        self.startup_timeout = startup_timeout
        self.use_pty = (os.name == "posix") if use_pty is None else use_pty
        if env is None:
            env = dict(os.environ)
            env["PATH"] = os.path.expanduser("~/.elan/bin") + os.pathsep + env.get("PATH", "")
        self.env = env
        self.proc: subprocess.Popen | None = None
        self.header_env: int | None = None
        self.startup_seconds: float | None = None
        self.import_seconds: float | None = None
        self.restarts = 0
        self._q: queue.Queue = queue.Queue()
        self._stderr = None
        self._noise: list[str] = []   # non-JSON stdout, kept for error messages

    # ------------------------------------------------------------ process
    def start(self) -> None:
        self.close()
        try:
            self._launch()
            t0 = time.monotonic()
            self._expect_ok(self.send({"cmd": "#eval 1"}, self.startup_timeout), ReplStartupTimeout,
                            f"the REPL did not answer a trivial command within {self.startup_timeout:.0f}s")
            self.startup_seconds = round(time.monotonic() - t0, 1)
            if self.header is not None:
                t1 = time.monotonic()
                resp = self.send({"cmd": self.header}, self.import_timeout)
                self._expect_ok(resp, ReplImportTimeout,
                                f"the header import did not finish within {self.import_timeout:.0f}s")
                self.header_env = resp.env
                self.import_seconds = round(time.monotonic() - t1, 1)
        except BaseException:
            self.close()   # never leave a REPL holding several GB of memory behind
            raise

    def _launch(self) -> None:
        self._q, self._noise, self.header_env = queue.Queue(), [], None
        self._stderr = tempfile.TemporaryFile()
        kw: dict = {"start_new_session": True} if os.name == "posix" else {}
        if self.use_pty:
            import pty
            import tty
            master, slave = pty.openpty()
            try:
                tty.setraw(slave)      # no newline translation, no echo
                self.proc = subprocess.Popen(self.cmd, cwd=str(self.workdir), stdin=subprocess.PIPE, stdout=slave,
                                             stderr=self._stderr, env=self.env, **kw)
            except BaseException:
                os.close(master)
                raise
            finally:
                os.close(slave)
            out = os.fdopen(master, "rb", 0)
        else:
            self.proc = subprocess.Popen(self.cmd, cwd=str(self.workdir), stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=self._stderr, env=self.env, **kw)
            out = self.proc.stdout
        threading.Thread(target=self._reader, args=(out, self._q), daemon=True).start()

    def _expect_ok(self, resp: LeanResponse, timeout_cls: type, what: str) -> None:
        if resp.timeout:
            raise timeout_cls(f"{what}. {self.diagnostics()}")
        if resp.failure or resp.errors or resp.env is None:
            raise ReplError(f"REPL initialisation failed: failure={resp.failure} "
                            f"errors={[m.data for m in resp.errors][:3]}. {self.diagnostics()}")

    def diagnostics(self) -> str:
        alive = self.proc is not None and self.proc.poll() is None
        return (f"[cmd={self.cmd} cwd={self.workdir} pty={self.use_pty} alive={alive} "
                f"exit={self.proc.returncode if self.proc else None} stderr_tail={self._stderr_tail()!r} "
                f"non_json_stdout={''.join(self._noise)[-500:]!r}]")

    def _stderr_tail(self, n: int = 1500) -> str:
        try:
            size = os.fstat(self._stderr.fileno()).st_size
            # The child writes through the same file offset, so read without moving it.
            if hasattr(os, "pread"):
                return os.pread(self._stderr.fileno(), n, max(0, size - n)).decode("utf-8", "replace")
            if self.proc is not None and self.proc.poll() is None:
                return "(not readable while the process is running)"
            self._stderr.seek(max(0, size - n))
            return self._stderr.read().decode("utf-8", "replace")
        except (AttributeError, OSError, ValueError):
            return ""

    @staticmethod
    def _reader(out, q: queue.Queue) -> None:
        """Read raw bytes, split into lines, emit blank-line separated chunks; None marks end of output."""
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        read = getattr(out, "read1", out.read)
        pending, buf = "", []
        try:
            while True:
                try:
                    data = read(65536)
                except (OSError, ValueError):   # EIO: the terminal's last writer has exited
                    data = b""
                if not data:
                    break
                pending += decoder.decode(data)
                *lines, pending = pending.split("\n")
                for line in lines:
                    if line.strip():
                        buf.append(line + "\n")
                    elif buf:
                        q.put("".join(buf))
                        buf = []
            if pending.strip():
                buf.append(pending)
            if buf:
                q.put("".join(buf))
        finally:
            q.put(None)
            try:
                out.close()
            except OSError:
                pass

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None:
            # `lake exe repl` runs the REPL as a child process, so the whole process group must be killed.
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except (OSError, ProcessLookupError):
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            try:
                proc.stdin.close()
            except OSError:
                pass
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None

    def restart(self) -> None:
        self.restarts += 1
        self.start()

    # ------------------------------------------------------------ commands
    def send(self, payload: dict, timeout: float) -> LeanResponse:
        if self.proc is None or self.proc.poll() is not None:
            raise ReplError(f"REPL process is not running. {self.diagnostics()}")
        try:
            self.proc.stdin.write((json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.proc.stdin.flush()
        except OSError as exc:
            return LeanResponse(failure=f"REPL process exited (EOF): {exc}")
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return LeanResponse(timeout=True)
            try:
                chunk = self._q.get(timeout=remaining)
            except queue.Empty:
                return LeanResponse(timeout=True)
            if chunk is None:
                return LeanResponse(failure="REPL process exited (EOF)")
            obj = self._parse(chunk)
            if obj is not None:
                return LeanResponse.from_json(obj)
            self._noise.append(chunk)   # e.g. lake messages: keep waiting for the JSON reply

    @staticmethod
    def _parse(chunk: str) -> dict | None:
        """JSON object in `chunk`, ignoring complete non-JSON lines printed directly before it."""
        lines = chunk.splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.lstrip().startswith("{"):
                try:
                    obj = json.loads("".join(lines[i:]))
                except json.JSONDecodeError:
                    continue
                return obj if isinstance(obj, dict) else None
        return None

    def check(self, code: str, timeout: float) -> LeanResponse:
        """Elaborate `code` in the header environment. Restarts the REPL after a timeout or crash."""
        payload: dict = {"cmd": code}
        if self.header_env is not None:
            payload["env"] = self.header_env
        try:
            resp = self.send(payload, timeout)
        except ReplError as exc:
            resp = LeanResponse(failure=str(exc))
        if resp.timeout or self.proc is None or (resp.failure and "EOF" in resp.failure):
            self.restart()
        return resp

    def __enter__(self) -> "LeanRepl":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
