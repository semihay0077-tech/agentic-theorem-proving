"""Lean toolchain installation, pinned Mathlib checkout, resumable builds and archiving.

Everything here runs on a Colab (Linux) VM. Nothing should be executed on the low-memory local machine.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

ELAN_BIN = Path(os.path.expanduser("~/.elan/bin"))


class ToolchainError(RuntimeError):
    pass


def _env() -> dict:
    env = dict(os.environ)
    env["PATH"] = f"{ELAN_BIN}:{env.get('PATH', '')}"
    return env


def run(cmd: list[str] | str, cwd: str | Path | None = None, log_file: str | Path | None = None,
        timeout: float | None = None, check: bool = True, shell: bool = False) -> subprocess.CompletedProcess:
    """Run a command, tee-ing combined output to `log_file`. Raises ToolchainError with the log tail."""
    res = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout,
                         env=_env(), shell=shell)
    out = (res.stdout or "") + (res.stderr or "")
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(f"\n$ {cmd if isinstance(cmd, str) else ' '.join(cmd)}\n{out}\n[exit {res.returncode}]\n")
    if check and res.returncode != 0:
        tail = "\n".join(out.strip().splitlines()[-40:])
        raise ToolchainError(f"Command failed (exit {res.returncode}): {cmd}\n--- output tail ---\n{tail}")
    return res


# ------------------------------------------------------------------ elan
def install_elan(installer_url: str, log_file: str | Path | None = None) -> str:
    if (ELAN_BIN / "elan").exists():
        return run([str(ELAN_BIN / "elan"), "--version"], log_file=log_file).stdout.strip()
    run(f"curl -sSfL {installer_url} -o /tmp/elan-init.sh && sh /tmp/elan-init.sh -y --default-toolchain none",
        shell=True, log_file=log_file)
    return run([str(ELAN_BIN / "elan"), "--version"], log_file=log_file).stdout.strip()


def ensure_toolchain(mathlib_dir: str | Path, name: str, log_file: str | Path | None = None) -> str:
    """Install the pinned Lean toolchain explicitly. A fresh runtime does not have it, and the first REPL start should not
    have to download it within its start-up time limit."""
    installed = run([str(ELAN_BIN / "elan"), "toolchain", "list"], check=False).stdout
    if name not in installed:
        for attempt in (1, 2, 3):
            r = run([str(ELAN_BIN / "elan"), "toolchain", "install", name], log_file=log_file, check=False, timeout=1800)
            if r.returncode == 0:
                break
            if attempt < 3:
                time.sleep(10)
    out = run([str(ELAN_BIN / "lean"), "--version"], cwd=mathlib_dir, log_file=log_file, timeout=1800).stdout.strip()
    want = name.split(":v")[-1]
    if f"version {want}" not in out:
        raise ToolchainError(f"Expected Lean {want}, got: {out!r}")
    return out


# ------------------------------------------------------------------ checkout
def clone_at_commit(repo: str, commit: str, dest: str | Path, log_file: str | Path | None = None) -> str:
    """Shallow checkout of exactly `commit`. Re-uses an existing checkout if HEAD already matches."""
    dest = Path(dest)
    if dest.exists():
        head = run(["git", "rev-parse", "HEAD"], cwd=dest, check=False).stdout.strip() \
            if (dest / ".git").exists() else ""
        if head == commit:
            return head
        raise ToolchainError(f"{dest} exists but HEAD is {head or 'unknown'}, expected {commit}. "
                             f"It is not a valid checkout of the pinned commit; delete {dest} and re-run.")
    # Clone into a temporary sibling and rename only when the checkout is verified, so an interrupted
    # clone never leaves a half-populated `dest`.
    tmp = dest.with_name(dest.name + ".clone_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    run(["git", "init", "-q"], cwd=tmp, log_file=log_file)
    run(["git", "remote", "add", "origin", repo], cwd=tmp, log_file=log_file)
    run(["git", "fetch", "-q", "--depth", "1", "origin", commit], cwd=tmp, log_file=log_file, timeout=1800)
    run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=tmp, log_file=log_file)
    head = run(["git", "rev-parse", "HEAD"], cwd=tmp).stdout.strip()
    if head != commit:
        shutil.rmtree(tmp, ignore_errors=True)
        raise ToolchainError(f"Checked out {head}, expected {commit}")
    os.replace(tmp, dest)
    return head


def read_provenance(mathlib_dir: str | Path) -> dict:
    d = Path(mathlib_dir)
    prov = {"toolchain": (d / "lean-toolchain").read_text().strip()}
    man = json.loads((d / "lake-manifest.json").read_text())
    prov["packages"] = [{"name": p.get("name"), "url": p.get("url"), "rev": p.get("rev"),
                         "inputRev": p.get("inputRev")} for p in man.get("packages", [])]
    prov["head"] = run(["git", "rev-parse", "HEAD"], cwd=d).stdout.strip()
    return prov


def verify_provenance(prov: dict, candidate: dict) -> list[str]:
    """Compare a checkout with the expected values from configs/lean_envs.yaml."""
    problems = []
    if prov["head"] != candidate["commit"]:
        problems.append(f"HEAD {prov['head']} != {candidate['commit']}")
    if prov["toolchain"] != candidate["expected_toolchain"]:
        problems.append(f"toolchain {prov['toolchain']!r} != {candidate['expected_toolchain']!r}")
    exp = candidate.get("expected_repl_package")
    if exp:
        got = [p for p in prov["packages"] if p["name"] == exp["name"]]
        if not got:
            problems.append(f"package {exp['name']} missing from lake-manifest.json")
        elif got[0]["rev"] != exp["rev"]:
            problems.append(f"{exp['name']} rev {got[0]['rev']} != {exp['rev']}")
    return problems


# ------------------------------------------------------------------ builds
_CORRUPT_RX = re.compile(r"(?:failed to read file|incompatible header|invalid header|could not read)\s+'?([^'\s:]+\.olean)")


def corrupt_outputs(log_text: str) -> list[str]:
    """Paths of .olean files that Lean reported as unreadable (typically after an interrupted build)."""
    return sorted(set(_CORRUPT_RX.findall(log_text)))


_PROGRESS_RX = re.compile(r"\[(\d+)/(\d+)\]")


def _mem_available() -> int | None:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _last_progress(log_file: Path, tail_bytes: int = 65536) -> str | None:
    try:
        with open(log_file, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - tail_bytes))
            text = fh.read().decode("utf-8", errors="ignore")
    except OSError:
        return None
    hits = _PROGRESS_RX.findall(text)
    return f"{hits[-1][0]}/{hits[-1][1]}" if hits else None


def timed_build(mathlib_dir: str | Path, max_seconds: float, log_file: str | Path, target: list[str] | None = None,
                report_every: float = 600, printer=print, cpu_limit: int | None = None) -> tuple[str, dict]:
    """Run `lake build` for at most `max_seconds`; interrupt gracefully afterwards.

    Returns (status, info) with status in {"complete", "interrupted", "failed"} and info containing the
    minimum MemAvailable observed, the last Lake progress counter and the exit code. Lake builds incrementally,
    so an interrupted build resumes on the next call; truncated outputs are handled by repair_corrupt_outputs().

    Parallelism: Lake v4.9 has no job-count option (verified against its CLI help). `cpu_limit` pins the build
    to the first N CPUs with `taskset` to limit CPU contention; it does not reduce the number of Lean processes
    Lake spawns, so it is not a memory limit. Memory is monitored and reported instead.
    """
    cmd = [str(ELAN_BIN / "lake"), "build", *(target or [])]
    if cpu_limit and shutil.which("taskset"):
        cmd = ["taskset", "-c", f"0-{max(0, cpu_limit - 1)}", *cmd]
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    info: dict = {"min_mem_available": None, "progress": None, "exit_code": None, "cmd": cmd}
    with open(log_file, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(cmd)}  (max {max_seconds:.0f}s)\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(mathlib_dir), stdout=fh, stderr=subprocess.STDOUT, env=_env(),
                                start_new_session=True)
        t0 = last_report = time.monotonic()
        status = None
        while proc.poll() is None:
            mem = _mem_available()
            if mem is not None and (info["min_mem_available"] is None or mem < info["min_mem_available"]):
                info["min_mem_available"] = mem
            now = time.monotonic()
            if now - last_report >= report_every:
                last_report = now
                info["progress"] = _last_progress(log_file)
                msg = f"[build] {int((now - t0) / 60)} min elapsed | Lake progress {info['progress'] or 'n/a'}"
                if mem:
                    msg += f" | MemAvailable {mem / 2**30:.1f} GB"
                printer(msg)
            if now - t0 > max_seconds:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                fh.write("\n[interrupted by timed_build]\n")
                status = "interrupted"
                break
            time.sleep(10)
        info["exit_code"] = proc.returncode
        fh.write(f"\n[exit {proc.returncode}]\n")
    info["progress"] = _last_progress(log_file)
    if status is None:
        status = "complete" if proc.returncode == 0 else "failed"
    if status == "failed" and proc.returncode in (-9, 137):
        info["hint"] = "Process killed (exit -9/137): probably out of memory. Use a High-RAM runtime and re-run."
    return status, info


def repair_corrupt_outputs(mathlib_dir: str | Path, log_text: str) -> list[str]:
    """Delete .olean/.ilean/.trace files that Lean reported as unreadable so that lake rebuilds them."""
    removed = []
    for p in corrupt_outputs(log_text):
        path = Path(p) if os.path.isabs(p) else Path(mathlib_dir) / p
        for suffix in (".olean", ".ilean", ".trace"):
            q = path.with_suffix(suffix)
            if q.exists():
                q.unlink()
                removed.append(str(q))
    return removed


def count_build_outputs(mathlib_dir: str | Path) -> dict:
    d = Path(mathlib_dir)
    src = sum(1 for _ in (d / "Mathlib").rglob("*.lean")) if (d / "Mathlib").exists() else 0
    built = sum(1 for _ in (d / ".lake" / "build" / "lib" / "Mathlib").rglob("*.olean")) \
        if (d / ".lake" / "build" / "lib" / "Mathlib").exists() else 0
    return {"mathlib_sources": src, "mathlib_oleans": built}
