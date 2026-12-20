# Reproducibility

| Mode | Reproduces | Needs | Command |
|---|---|---|---|
| **A** demonstration | how the systems decide (SIMULATED Lean and model) | CPU | `python scripts/demo.py` |
| **B** published analyses | every statistic of the main text from saved records | CPU | `python scripts/analyze_results.py` |
| **B, full** | the complete final analysis incl. integrity audit, action and router statistics | CPU, ~1.5 GB RAM, the two result bundles | `python scripts/analyze_results.py --full --b8b <final_results_bundle.zip> --b8c <stage8c_results_bundle.zip>` |
| **C** experiments | new model inference and Lean verification | A100, Lean E1 build, persistent folder | `scripts/prepare_*.py`, `scripts/run_*.py` |

## What is reproduced exactly, and what is not
* **Exactly, from saved records (Mode B):** all solve rates, differences, exact p-values, Holm and McNemar results,
  bootstrap intervals (fixed seed 20261219; NumPy's `default_rng`), token statistics and anytime curves. The default
  mode compares 6,128 recomputed values with `results/summary/stage9_results.json`; the full mode reproduces that file
  byte for byte (verified for this repository with NumPy 1.26.4; the default mode was also verified with NumPy 2.2.6).
* **Exactly, with the recorded call cache (Mode C):** re-running an experiment in the same persistent folder reuses
  every recorded model call, so the analysed outputs are reproduced; Lean verdicts close to the time limits may vary.
* **Not bit-for-bit (Mode C without the cache):** GPU sampling is not deterministic across hardware, drivers or
  library versions. A fresh run gives different samples; the statistical conclusions are what can be compared.

## Large artifacts (not in this repository)
| Artifact | Size | Where |
|---|---|---|
| `final_results_bundle.zip` (original test runs, Stages 7–8B: 3,432 episodes with full histories, calibration, approval, pilot) | 3.4 MB | reproducibility archive (not public) |
| `stage8c_results_bundle.zip` (extension, Stage 8C: 9,240 episodes, manifests, raw ProofNet/MOBench copies, statement audit) | 9.0 MB | reproducibility archive (not public) |
| Lean E1 + Mathlib build, declaration dump, BM25 index | several GB | rebuilt by `prepare_environment.py` / `build_retrieval_index.py` |
| Model weights (Goedel-Prover-V2-8B, ~16 GB in BF16) | – | Hugging Face, pinned revision |
| Model call cache of the study | large | not distributed |

The bundles contain third-party benchmark text and model-generated proofs, so they are distributed separately from the
code. They are archived privately; no public DOI or download link exists yet.

## Mode C on Google Colab
`notebooks/02_Reproduce_Experiments_Colab.ipynb` installs the repository, mounts Google Drive as the persistent
folder (`ATP_DRIVE_ROOT`), uses `/content/atp_work` as the local folder (`ATP_LOCAL_ROOT`) and runs the scripts. All
steps are resumable: after a disconnect, run the same cell again; finished work is skipped and checkpoints are reused.

Order: `prepare_environment` → `prepare_datasets` → `build_retrieval_index` → `freeze_benchmarks` →
`check_integration --part lean` → (A100) `check_integration --part gpu` → `run_pilot` → `run_calibration` → `run_main`
→ `run_multiseed` → `prepare_extension` (CPU) → `run_extension` → `analyze_results` → `generate_figures`.

Safeguards that are part of the code: test runs refuse to start without the frozen calibration and a matching approval
record; only approved systems and pre-specified seeds can run; a run key mismatch means a record is not reused; the
extension manifests and the additional-seed records are protected against changes.

## Software versions of the study
Lean v4.9.0-rc1 with the pinned Mathlib; Goedel-Prover-V2-8B @ `dfd02e6271a58375dfbf3ece0175277cf6b6a89a` (BF16);
vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.22.2, CUDA 13.0 (installed with `uv --exclude-newer 2026-12-01`);
Python 3.12 on Colab for inference; NVIDIA A100 40 GB (original test runs) and 80 GB (extension).
