# Third-party materials

This repository distinguishes two kinds of material.

* **Original implementation** (MIT License proposed, subject to final author and rights-holder approval; see
  `LICENSE`): all code, configuration, tests, notebooks and documentation written for this project, and the derived
  result files (identifiers, statement hashes, per-episode outcomes, statistics, figures).
* **Third-party materials** (listed below): used by the code, downloaded at pinned versions when the experiments are
  reproduced, and **not redistributed** here. Their own licences and terms apply.

Licence information below was checked on the source pages on 2026-12-20. Licences can change; check the source again
before redistributing any of these materials.

## Models and software
| Component | Used for | Pinned version | Licence as stated by the source |
|---|---|---|---|
| Goedel-Prover-V2-8B (Goedel-LM, Hugging Face) | the theorem-proving model | revision `dfd02e6271a58375dfbf3ece0175277cf6b6a89a` | Apache-2.0 (model-card metadata and README) |
| Qwen3-8B-Base (base model of Goedel-Prover-V2-8B) | upstream of the model | – | Apache-2.0 (model-card metadata); the direct parent Qwen/Qwen3-8B was not checked |
| Goedel-Prover-V2 code (prompt templates followed in `src/atp/agent/prompts.py`; miniF2F cross-check copy) | prompts, data cross-check | commit `2e9036e1` | Apache-2.0 according to the README badge; no LICENSE file in the repository |
| Lean 4 | proof assistant | v4.9.0-rc1 | Apache-2.0 |
| Mathlib, fork `xinhjBrant/mathlib4` | library | `2f65ba7f` | Apache-2.0 (fork and upstream) |
| Lean REPL, fork `xinhjBrant/repl` | verification | `3334a97b` | **no licence stated on the fork**; upstream `leanprover-community/repl` is Apache-2.0; the fork adds a file adapted from LeanDojo (licence not checked) |
| vLLM | inference | 0.34.0 | Apache-2.0 |
| PyTorch, Transformers, NumPy, PyYAML, Matplotlib | inference, analysis | see `requirements*.txt` | their own permissive licences (not individually re-checked) |

## Benchmarks
| Benchmark (copy used) | Pinned version | Licence / terms as stated by the source |
|---|---|---|
| miniF2F, Lean 4 version from `deepseek-ai/DeepSeek-Prover-V1.5` (`datasets/minif2f.jsonl`) | `2c4ba911` | DeepSeek-Prover-V1.5: code under MIT (`LICENSE-CODE`); model weights and "Complementary Material" under the DeepSeek Model License (`LICENSE-MODEL`), which includes use-based restrictions. Which licence covers the dataset files is not stated explicitly. Original miniF2F (`openai/miniF2F`): no repository-level licence; the Lean folder is Apache-2.0 per the README |
| ProofNet, Lean 4 version from `deepseek-ai/DeepSeek-Prover-V1.5` (`datasets/proofnet.jsonl`) | `2c4ba911` | as above for the DeepSeek copy; original ProofNet (`zhangir-azerbayev/ProofNet`): MIT |
| PutnamBench subset, `eth-sri/optimizing-lean-agents` | `e6c78653` | MIT (LICENSE file) for that repository |
| PutnamBench official headers, `trishullab/PutnamBench` (seven `open` lines in `configs/putnam_headers.json`) | `5fb50bb` | README: Apache-2.0 for Lean 4; informal statements "available with permission from the MAA"; the authors ask not to post proofs of the problems publicly |
| MathOlympiadBench, Hugging Face `Goedel-LM/MathOlympiadBench` | `1397f5ec` | Apache-2.0 (dataset-card metadata) |
| `AI-MO/minif2f_test` (optional cross-check) | `5def3183` | Apache-2.0 (dataset-card metadata) |

## What this repository contains from these sources
Only identifiers (problem names, ids, source keys, splits), SHA-256 hashes of statements, short Lean header lines
(`configs/putnam_headers.json`), and the outcomes and statistics of the study. No statement text, informal problem text,
proof or model weight is included. Consistent with the PutnamBench request, **no proofs of PutnamBench problems are
published here**. The separate reproducibility archive (not part of this repository) contains model-generated proofs,
including proofs of PutnamBench problems, and full copies of benchmark files; it must not be made public without
checking these terms.

## Attribution
* B3 adapts the cost-quality router of Rögnvaldsson et al. (arXiv:2606.04883; `eth-sri/optimizing-lean-agents`, MIT),
  following its description and `CostQualityPolicy` (see `src/atp/agent/policies.py::BinaryRouter`).
* Prompts follow the Goedel-Prover-V2 templates (Apache-2.0 per its README); attribution is in
  `src/atp/agent/prompts.py`.
* Please cite the benchmarks (miniF2F arXiv:2109.00110; ProofNet arXiv:2302.12433; PutnamBench arXiv:2407.11214;
  MathOlympiadBench/Goedel-Prover-V2) and the model when using these results.
