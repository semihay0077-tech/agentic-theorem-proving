# Limitations and threats to validity

**Statistical.** The primary comparison (M1 − B3 on the 385 new theorems, +1.13 pp, p = 0.099) is not statistically
significant, and non-significance is not evidence of equivalence. The ProofNet result (+2.94 pp, Holm p = 0.0039) is
secondary and exploratory: the benchmark family and its correction were defined after the data were seen. Only three
seeds were run and intervals are conditional on them. The original and combined sets are not confirmatory. No
ablation effect survives the Holm correction. Bootstrap endpoints vary slightly between implementations.

**Internal.** B3 is an adapted re-implementation of Rögnvaldsson et al.; with its development calibration it
degenerated almost to resampling, so the primary contrast is effectively feedback-driven routing versus resampling.
M1's calibration rests on 58 development actions with 2 successes. Wall-clock verification limits make a few verdicts
load-dependent; one candidate crashed the REPL and its status is unknown. Shared calls make the systems dependent (by
design, for the paired comparison), which also prevents wall-clock comparisons.

**External.** PutnamBench and MathOlympiadBench are selected subsets (the MathOlympiadBench subset excludes statements
with local definitions). 16 of ProofNet's 186 problems were excluded. The pinned Lean 4.9 environment may inflate
library-name errors. One prover, one budget and one hardware class were tested. Training contamination of the prover
cannot be excluded; name-based leakage checks cannot detect memorised proofs.

**Deviations from the proposal.** One prover instead of several; wall-clock time dropped as a cost measure; the
learned-router ablation replaced by a cost-term ablation and no learned classifier trained; automated re-verification
of all accepted proofs instead of a manual audit of a subset. See also `docs/protocol_deviations.md`.

**Software.** The research code was written for Google Colab (paths such as `/content`, a `/content/vllm_env` virtual
environment). Mode C outside Colab needs equivalent folders and a Linux system with the NVIDIA stack; it was not tested
outside Colab.
