"""Mode C session setup: the steps that the original Colab notebooks ran before any experiment, as functions.

The original notebooks (Stage 2: notebook 01; Stages 3-8: notebook 02, Section 1) did exactly this:
  1. point the package at a persistent folder (`ATP_DRIVE_ROOT`, Google Drive on Colab) and a fast local folder
     (`ATP_LOCAL_ROOT`), 2. build `pipeline.Workspace(Config.load(configs/))`, 3. `ws.init()`,
  4. `integration.preflight(ws)` (GPU/disk/tools check and presence of the Lean, declaration and BM25 artifacts),
  5. `integration.setup_lean` (Lean E1 + verifier workers), `runner.open_retriever`, `integration.setup_gpu` (vLLM).
Nothing here changes a setting: configuration comes from configs/ and the hardware profile from the detected GPU.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--drive-root", default=os.environ.get("ATP_DRIVE_ROOT"),
                    help="persistent project folder (artifacts, datasets, experiments); default: $ATP_DRIVE_ROOT, "
                         "else configs/project.yaml (paths.drive_root)")
    ap.add_argument("--local-root", default=os.environ.get("ATP_LOCAL_ROOT"),
                    help="fast local working folder (Lean build, temporary files); default: $ATP_LOCAL_ROOT")
    ap.add_argument("--dry-run", action="store_true", help="print what would run and exit (no Lean, no GPU)")
    return ap


def open_workspace(drive_root: str | None = None, local_root: str | None = None, preflight: bool = False):
    """Returns `atp.pipeline.Workspace` for the given folders (the original Section 1 of the notebooks)."""
    if drive_root:
        os.environ["ATP_DRIVE_ROOT"] = str(drive_root)
    if local_root:
        os.environ["ATP_LOCAL_ROOT"] = str(local_root)
    from atp import pipeline
    from atp.config import Config
    ws = pipeline.Workspace(Config.load(ROOT / "configs"))
    ws.init()
    if preflight:
        from atp.experiment import integration
        integration.preflight(ws)
    return ws


def open_lab(ws, need_gpu: bool = True):
    """Starts the Lean workers, loads the BM25 index and, with `need_gpu`, starts the model backend. Returns
    (verifier, retriever, lab or None)."""
    from atp.experiment import integration as it, runner
    verifier = it.setup_lean(ws)
    retriever = runner.open_retriever(ws)
    lab = it.setup_gpu(ws, verifier, retriever) if need_gpu else None
    return verifier, retriever, lab


def plan(title: str, steps: list[str]) -> None:
    print(title)
    for i, s in enumerate(steps, 1):
        print(f"  {i}. {s}")


def require_a100(stage: str) -> None:
    """The hardware guard of the original Stage 8B/8C launchers: the approved configuration ran on an A100 with vLLM
    0.34.0, which needs a CUDA >= 13.0 driver. Nothing is started otherwise."""
    from atp.model import backends
    gpu = backends.gpu_info()
    if not gpu or "A100" not in gpu["name"]:
        raise RuntimeError(f"{stage}: an A100 is required, as in the study; this runtime has {gpu and gpu['name']}. "
                           "Nothing was started.")
    if gpu["cuda"] and gpu["cuda"] < 13.0:
        raise RuntimeError(f"{stage}: this driver (CUDA {gpu['cuda']}) cannot run vLLM 0.34.0. Nothing was started.")
