# Datasets and benchmark manifests

## Sources (pinned)
| Benchmark | Source | Pin | Licence / terms (checked on the source pages 2026-12-20; details in `THIRD_PARTY_NOTICES.md`) |
|---|---|---|---|
| miniF2F (Lean 4.9) | `deepseek-ai/DeepSeek-Prover-V1.5`, `datasets/minif2f.jsonl` | commit `2c4ba9119eef74d0d611f494261b2c5bae98c69a` | DeepSeek-Prover-V1.5: code MIT, model and "Complementary Material" DeepSeek Model License (dataset files not explicitly assigned) |
| miniF2F cross-check | `Goedel-LM/Goedel-Prover-V2`, `dataset/minif2f.jsonl` | `2e9036e118464aa96a8bebaf9f5b9d091aa3585c` | Apache-2.0 (README badge) |
| miniF2F corrections reference (optional) | Hugging Face `AI-MO/minif2f_test` | `5def318348521dfc34875045a9ecddf729a2b49f` | Apache-2.0 |
| PutnamBench subset (85 problems, rewritten for Lean 4.9) | `eth-sri/optimizing-lean-agents`, `dataset/putnam_rewrite_solved.jsonl` + train/test split file | `e6c78653027a3b9c7ae5793363098a9834bf8fb3` | MIT |
| PutnamBench official headers | `trishullab/PutnamBench` | `5fb50bb` (seven `open` lines, `configs/putnam_headers.json`) | Apache-2.0 for Lean 4 (README); do not post proofs publicly; informal statements need MAA permission |
| ProofNet test (Lean 4) | `deepseek-ai/DeepSeek-Prover-V1.5`, `datasets/proofnet.jsonl` | `2c4ba911…`, SHA-256 `4a4d4fd69f45d618…` | as miniF2F above (DeepSeek copy); original ProofNet: MIT |
| MathOlympiadBench | Hugging Face `Goedel-LM/MathOlympiadBench`, `MOBench.jsonl` | `1397f5ece2baea32fc65c0a156d7670fc9842f5b`, SHA-256 `f286b8942a7b9517…` | Apache-2.0 (dataset card) |

Statements, headers and proofs are **not redistributed** in this repository. The manifests list identifiers, source
keys, categories and the SHA-256 of each statement, so that the exact set can be rebuilt from the pinned sources and
checked (`scripts/prepare_datasets.py`, `scripts/prepare_extension.py`).

## Original benchmark (miniF2F + PutnamBench subset)
* Every statement was elaborated in Lean E1 with `autoImplicit false` (`atp.datasets.audit`).
* Duplicates: exact normalised statements and character 5-gram Jaccard ≥ 0.85 (`atp.datasets.dedup`).
* Leakage: benchmark names in Mathlib declarations and imported sources (`atp.retrieval.leakage`); the BM25 corpus
  excludes benchmark-named declarations (`atp.retrieval.corpus`).
* Header corrections: problem-specific official `open` lines for seven PutnamBench statements (two of them test
  problems), with type-equality checks (`docs/protocol_deviations.md`, PD-02).
* Review: of 19 flagged miniF2F-test items, 2 kept and 17 excluded (`configs/review_decisions.json`).
* Splits (`benchmarks/splits/splits_frozen.json`, fingerprint `03ac89af0b4fef1a…`): disjoint development (286),
  pilot (40, a subset of development problems) and test (143 = 100 miniF2F-test drawn from the 227 eligible by a
  pre-registered hash-ranked stratified procedure, and the 43 test problems of the PutnamBench subset).

## Extension (385 problems, added after the original test runs were complete and frozen)
Rules R0–R6 (`benchmarks/manifests/evaluation_set_528.meta.json`): R0 ProofNet `def` entries are not theorems;
R1 elaboration with `autoImplicit false` in E1; R2 exact duplicates; R3 near duplicates (Jaccard ≥ 0.85); R4 same
competition problem; R5 benchmark identifiers in the environment or imported sources; R6 statements needing their own
definitions or notation (the frozen verifier accepts only `open` lines in headers). Problem ids that were shared by
different ProofNet records received a hash suffix (a correction made before the extension manifests were frozen; the source name is kept in `extra.source_id`).

| Benchmark | Selection |
|---|---|
| miniF2F | the remaining 127 eligible test problems |
| ProofNet test | 186 − 7 `def` − 8 needing header definitions − 1 failing the Lean audit = **170** |
| MathOlympiadBench | 360 − 225 needing own definitions − 17 competition duplicates − 30 failing the Lean audit = **88** (all eligible; a deterministic stratified selection would have applied above 100). No solved labels, reference proofs or published success rates were used. |

Manifest fingerprints: original 143 `2029491ef6b20c2f…`, new 385 `bce60d0a50c71a0c…`, expanded 528 `b5ea780d34b89b92…`.
