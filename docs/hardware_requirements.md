# Hardware requirements

| Mode | Hardware | Memory / disk | Time |
|---|---|---|---|
| A – demonstration | any CPU | < 1 GB RAM | seconds |
| B – published analyses | any CPU | < 1 GB RAM (`--full`: ~1.5 GB) | seconds (`--full`: 5–10 minutes) |
| Tests and CI | any CPU | < 2 GB RAM | ~2–3 minutes |
| C – Lean environment | CPU runtime | ≥ 15 GB free disk; RAM for Lean workers | Mathlib build: hours, once (checkpointed) |
| C – experiments | NVIDIA A100, BF16 (40 GB or 80 GB), CUDA ≥ 13.0 driver | ≥ 60 GB free disk | see below |

**Measured runtimes of the study** (sum of the recorded run sessions; excluding environment setup, model loading,
the pilot and the Lean build):

| Block | GPU | Wall time | Generated tokens (physical) |
|---|---|---:|---:|
| Original set, main (143 problems × 4 systems × 3 seeds) | A100 40 GB | 6.1 h | 13.0 M |
| Original set, ablations | A100 40 GB | 2.8 h | 5.1 M |
| Extension, main (385 × 4 × 3) | A100 80 GB | 13.0 h | 45.5 M |
| Extension, ablations | A100 80 GB | 7.6 h | 22.9 M |
| **Total** | | **29.5 h** | **86.5 M** |

Because identical calls are generated once, the physical cost was 3.1–3.4 times smaller than the logical tokens
charged to the systems. A re-run without the call cache costs about the same GPU time; costs in money depend on the
provider and are not estimated here. The driver of the original test runs refuses to run the approved scope unless the backend uses BF16, and the entry points
for the additional seeds and the extension
(`run_multiseed.py`, `run_extension.py`) refuse to start on GPUs other than an A100 or with a driver below CUDA 13.0,
as the original launchers did, because the frozen configuration was approved for that hardware class.
T4/L4 profiles (NF4 quantisation) exist in the code for development checks only; they were not used for any result.
