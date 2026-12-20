"""Hardware/environment inspection and storage-capacity checks (CPU-safe, no heavy imports)."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], timeout: int = 30) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def memory_info() -> dict:
    info = {}
    try:
        with open("/proc/meminfo", "r") as fh:
            for line in fh:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable", "SwapTotal"):
                    info[k] = int(v.strip().split()[0]) * 1024
    except OSError:
        pass
    return info


def disk_info(path: str | Path) -> dict | None:
    try:
        u = shutil.disk_usage(path)
        return {"path": str(path), "total": u.total, "used": u.used, "free": u.free}
    except OSError:
        return None


def in_colab() -> bool:
    return "google.colab" in sys.modules or os.path.exists("/content")


def gpu_info() -> dict:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    return {"present": bool(out), "nvidia_smi": out}


def snapshot(paths: list[str | Path] = ()) -> dict:
    """Environment snapshot written into every manifest."""
    snap = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "memory": memory_info(),
        "gpu": gpu_info(),
        "in_colab": in_colab(),
        "disks": [d for d in (disk_info(p) for p in paths) if d],
        "tools": {t: _run([t, "--version"]) for t in ("git", "curl", "zstd", "tar")},
        "elan": _run([os.path.expanduser("~/.elan/bin/elan"), "--version"]),
    }
    freeze = _run([sys.executable, "-m", "pip", "freeze"], timeout=120)
    snap["pip_freeze"] = freeze.splitlines() if freeze else None
    return snap


def storage_plan(drive_free_bytes: int | None, needs: dict[str, int]) -> dict:
    """Decide which artifacts can be persisted on Drive given the measured free space.

    `needs` maps artifact name -> estimated bytes, in priority order (small, essential first).
    Returns {"persist": [...], "skip": [...], "free": ..., "required": ...}. Unknown free space -> persist
    nothing large and report it.
    """
    plan = {"persist": [], "skip": [], "free": drive_free_bytes, "required": sum(needs.values())}
    remaining = drive_free_bytes if drive_free_bytes is not None else 0
    margin = 512 * 1024 * 1024  # keep 0.5 GB headroom
    for name, size in needs.items():
        if drive_free_bytes is not None and size + margin <= remaining:
            plan["persist"].append(name)
            remaining -= size
        else:
            plan["skip"].append(name)
    return plan
