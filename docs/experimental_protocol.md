# Experimental protocol

The study was carried out in numbered phases. The phase labels are kept because they are part of the frozen code
and data: module names (`stage7.py`, `stage8c.py`), the `stage` column of `results/episodes/episodes.csv.gz` and
result file names. The manuscript calls the original test runs Stages 7–8B and the extension Stage 8C.

| Phase | What happened | Code |
|---|---|---|
| 1 | Study design and research proposal (documents, not part of this repository) | – |
| 2 | Lean E1 build, benchmark acquisition and audit, duplicates, BM25 index, leakage checks, frozen splits | `atp.pipeline`, `atp.stage2_final` |
| 3–5 | Model backend, agent, verifier and integration checks with real Lean and a real GPU | `atp.experiment.integration` |
| 6 | Pilot on 40 development problems (B1, B2, EXPLORE); calibration; approval of the "intermediate" scope (2026-12-14) | `runner.run_pilot`, `calibrate`, `stage7.freeze` |
| 7 | Original 143 test problems, seed 101: main (B1, B2, B3, M1), then the four ablations | `stage7.run` |
| 8B | Seeds 202 and 303, same configuration, decided before seeing their results | `stage8.run` |
| 8C | 385 new problems (frozen manifests), all 8 systems × 3 seeds, unchanged code and run keys | `stage8c_data`, `stage8c.run` |
| 9 | Independent integrity audit and final statistics (CPU) | `atp_repro/stage9/stage9_analysis.py` |

**Fixed before any test output:** model revision, sampling (temperature 1.0, top-p 0.95), budget 32,768 generated
tokens per theorem, per-call caps, the controller and its calibration (frozen 2026-12-14), the systems and ablations,
the frozen test split, and the analysis plan of each stage. **Stopping** depended only on GPU availability and the
deadline, never on a p-value.

**Primary analysis (pre-specified before any output of the extension existed).** M1 − B3 solve rate on the 385 new theorems at
B = 32,768, seed-averaged per theorem; two-sided exact sign-flip (paired permutation) test on theorem-level sums;
95% percentile interval from a theorem-clustered bootstrap stratified by benchmark (10,000 resamples, seed 20261219).

**Secondary:** M1 − B1 and M1 − B2 (Holm over the two); each ablation − M1 (Holm over the four); outcomes after a
failed shared first attempt. **Also reported:** results by set, benchmark and seed (exact McNemar per seed); micro and
macro averages; tokens per episode and per solved theorem with bootstrap ratio intervals. **Exploratory:** Holm over
the four benchmark-level M1 − B3 comparisons (added in the final analysis); all action-level analyses are descriptive.

**Shared conditions.** One prover (Goedel-Prover-V2-8B, revision `dfd02e6…`, BF16, vLLM 0.34.0 on an A100), one
verifier, identical prompts, a shared first attempt, common random numbers (identical calls get identical samples and
are charged to every system that uses them), seeds 101/202/303 that never share calls.

Deviations from the research proposal (for example: one prover; wall-clock time dropped as a cost measure; the learned
router ablation replaced by a cost-term ablation; automated re-verification of all proofs instead of a manual audit of a
subset) are listed in `docs/protocol_deviations.md` and `docs/limitations.md`.
