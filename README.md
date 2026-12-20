# Beyond Binary Routing: Cost-Aware Multi-Action Agentic Theorem Proving in Lean 4

**Author:** Semih Ay

Research code, frozen configuration, saved experimental records and reproducibility tools for a controlled study of
**what an LLM theorem-proving agent should do after a failed proof attempt**. A manuscript describing the study has
been prepared; it has not been published. Please cite this repository with [`CITATION.cff`](CITATION.cff).

> **Main finding.** In a matched-budget comparison on 528 Lean 4 theorems, a calibrated multi-action controller solved
> slightly more theorems than an adapted binary router (+1.13 percentage points on the pre-specified primary set), but
> **the difference is not statistically significant** (exact p = 0.099). The controller did not differ from a fixed
> repair schedule. A secondary, **exploratory** analysis found a clear gain on ProofNet (+2.94 pp; Holm-adjusted
> p = 0.0039), where failures often reveal missing library knowledge. The evidence suggests that most of the value of
> agentic control in this setting comes from using compiler feedback, not from choosing among many actions.

---

## Contents
[Motivation](#motivation) · [Contributions](#contributions) · [Architecture](#architecture) · [The four actions](#the-four-actions) ·
[Controller](#the-m1-controller) · [Repository structure](#repository-structure) · [Installation](#installation) ·
[Quick start (CPU)](#quick-start-cpu-only) · [Reproducing the results](#reproducing-the-published-results-cpu-only) ·
[Running new experiments](#running-new-experiments-gpu) · [Benchmarks](#benchmarks) · [Results](#main-results) ·
[Ablations](#ablation-summary) · [Hardware](#hardware-requirements) · [Limitations](#reproducibility-and-limitations) ·
[Citation](#citation) · [License](#license-and-acknowledgments)

## Motivation
Open LLM provers such as Goedel-Prover-V2 produce Lean 4 proofs that are checked mechanically, but most of their
inference budget is spent on what to do after a failure: sample again, repair from the Lean error, look up library
lemmas, or decompose the theorem into lemmas. A recent cost-quality router (Rögnvaldsson et al., arXiv:2606.04883)
chooses between only two options, attempting the current target again or abandoning its decomposition, and suggests a
multi-action generalisation without evaluating it. This repository contains the controlled test of that extension:

* **RQ1:** Does multi-action routing increase the Lean-verified solve rate at equal token budgets, compared with
  fixed-step and binary-routing baselines?
* **RQ2:** Which feedback features and actions account for any gain?

## Contributions
1. **A matched-budget, paired design.** All systems share the prover, the verifier, the prompts, the first attempt and
   common random numbers; every generated token is charged, including tokens of calls shared between systems.
2. **A transparent, statistically calibrated multi-action controller (M1)** and an adapted re-implementation of the
   binary router (B3). M1 is a calibrated heuristic, not a trained neural policy or a reinforcement-learning agent.
3. **An audited evaluation:** 528 theorems from four benchmarks, three seeds, 12,672 episodes, a frozen analysis plan,
   exact theorem-level tests and an independent integrity audit of every record.
4. **An analysis of where routing helps:** action use, error categories, decomposition outcomes, benchmark heterogeneity.

This work does not claim a new prover, new training, state-of-the-art results, or the first multi-action proof agent.

## Architecture
![Agent architecture and routing loop](docs/images/architecture.png)

*All systems share everything except the routing decision. Source: [`results/figures/F12_architecture_flowchart.pdf`](results/figures/F12_architecture_flowchart.pdf).*

```mermaid
flowchart LR
    T[Lean 4 theorem<br/>frozen statement] --> F[Shared first attempt<br/>RETRY]
    F --> V{Lean verification<br/>T1 REPL + T2 compile}
    V -- verified --> OK[Accepted proof]
    V -- failed --> S[State: error category E1-E10,<br/>position of first error, history,<br/>failures, remaining budget]
    S --> R{Router<br/>B1 / B2 / B3 / M1}
    R --> A1[RETRY] & A2[REPAIR] & A3[RETRIEVE] & A4[REPLAN]
    A1 & A2 & A3 & A4 --> C[Charge generated tokens]
    C --> V
    C -. fewer than 1,024 of 32,768 tokens left .-> STOP[Stop: unsolved]
```

| System | Decision after a failed attempt |
|---|---|
| **B1** independent sampling | always `RETRY` |
| **B2** fixed self-correction | `REPAIR`, `REPAIR`, `RETRY`, repeated (the official Goedel-Prover-V2 pattern) |
| **B3** adapted binary router | after two attempts on a target: attempt again if q(s) − λ·c(s) ≥ 0, otherwise request a new breakdown |
| **M1** multi-action controller | eligible action with the highest calibrated success per expected token (below) |
| **Ablations of M1** | no cost term · no `REPAIR` · no `RETRIEVE` · no error features |

## The four actions
| Action | What it does | Eligible when | Per-call cap |
|---|---|---|---|
| `RETRY` | a fresh, independent whole proof | always | 16,384 tokens |
| `REPAIR` | the official Goedel-Prover-V2 correction dialogue with the Lean errors and open goals | the candidate has code, its category is not E8/E9, repair depth < 3 | 12,288 |
| `RETRIEVE` | top-5 BM25 Mathlib declarations not shown before; repair prompt if the error is local (E2/E4/E6 with ρ ≥ 0.5), otherwise a fresh-proof prompt | fewer than 4 `RETRIEVE`s and at least one new hit | 16,384 |
| `REPLAN` | a sketch with at most five intermediate claims, validated in Lean; each lemma proved separately; the assembled proof verified | at least 2 failed candidates and fewer than 3 `REPLAN`s | 8,192 per sketch / lemma |

Every candidate is verified the same way (statement inserted verbatim, REPL elaboration, independent compilation,
type equality with a reference copy, axioms within {propext, Classical.choice, Quot.sound}). Details:
[`docs/actions.md`](docs/actions.md), [`docs/lean_verification.md`](docs/lean_verification.md).

## The M1 controller
After each failed candidate with Lean error category *k*, M1 chooses among the eligible actions

$$a^\ast=\arg\max_{a\,\in\,\mathcal{E}}\ \mathrm{score}(a),\qquad
\mathrm{score}(a)=\frac{\hat p(a\mid k)\,m(a)}{\hat c(a)+1}$$

* $\hat p(a\mid k)$: success probability calibrated on development episodes only (smoothed frequencies shrunk to the
  action's marginal rate); falls back to the marginal rate when (a, k) was not observed;
* $m(a)$: fixed multiplicative modifiers: 0.7 per consecutive failure of *a*; ×1.3 for `REPAIR` after an improving
  repair, ×0.6 after a same-error repair; ×1.2 for `RETRIEVE` on E2 (unknown identifier); ×1.3 for `REPLAN` when the
  error diversity stagnates;
* $\hat c(a)$: expected generated tokens, the calibration mean shrunk with weight 3 towards the episode's own observations.

Ties go to lower cost, then the order `REPAIR`, `RETRIEVE`, `RETRY`, `REPLAN`. The episode stops when a proof is
verified, when fewer than 1,024 of the 32,768 tokens remain, after 64 actions, or when no action is eligible.
Code: [`src/atp/agent/policies.py`](src/atp/agent/policies.py) (`MultiActionRouter`, `eligible_actions`, `run_episode`).
Full specification, origin of every parameter and a worked numerical example: [`docs/controller.md`](docs/controller.md).

```text
$ python scripts/explain_controller.py --category E2        (frozen calibration; simulated first attempt)
Eligible actions: RETRY, REPAIR, RETRIEVE; not eligible: REPLAN
  REPAIR    p = 0.12037 (p_table[REPAIR|E2]); m = 1;  cost = 4934.4;  score = 2.439e-05
  RETRIEVE  p = 0.04593 (p_marginal);  m = 1.2 (E2);  cost = 8691.1;  score = 6.340e-06
  RETRY     p = 0.01471 (p_table[RETRY|E2]);  m = 0.7; cost = 6212.4;  score = 1.657e-06
Chosen: REPAIR
```

## Repository structure
```text
agentic-theorem-proving/
├── src/atp/              the research system, byte-identical to the code that produced the results
│   ├── agent/            state, features, actions (RETRY/REPAIR/RETRIEVE/REPLAN), decomposition, policies B1-B3/M1
│   ├── lean/             toolchain, REPL, worker pool, verifier, message taxonomy, snapshots
│   ├── retrieval/        Mathlib corpus, BM25, leakage scan
│   ├── model/            inference interfaces and backends (vLLM, Transformers fallback)
│   ├── datasets/         sources, loaders, audit, corrections, duplicates, splits
│   ├── experiment/       runner, calibration, integration checks, test-run drivers, analysis, reports
│   └── pipeline.py ...   benchmark preparation, configuration, artifacts, integrity, provenance
├── src/atp_repro/        reproducibility layer added for this repository (does not change src/atp)
│   ├── published.py      Mode B: recompute the published statistics from saved records
│   ├── demo.py, mock.py  Mode A: CPU demonstration with simulated Lean and model
│   ├── controller_example.py   worked M1 decision with the frozen calibration
│   ├── session.py        Mode C: workspace and Lean/model session setup
│   └── stage9/           the unchanged final analysis and figure scripts
├── configs/              frozen configuration (agent, Lean environments, datasets, experiment scopes)
├── scripts/              command-line entry points for every step (see below)
├── notebooks/            01_Quick_Start, 02_Reproduce_Experiments_Colab
├── benchmarks/           evaluation-set manifest (identifiers + statement hashes), frozen splits, source pins
├── results/              summary JSON, frozen calibration, tables, figures, compact episode table (12,672 rows)
├── tests/                157 regression tests of the research code (mock Lean/model) + 12 repository tests
├── docs/                 architecture, controller, actions, Lean, datasets, protocol, reproducibility, FAQ, ...
├── provenance/           SHA-256 of every file copied unchanged from the research code
├── lean/, schemas/       Lean declaration extractor template, JSON schemas of the records
└── .github/workflows/    CPU-only continuous integration
```
A map from manuscript sections and equations to source files: [`docs/code_navigation.md`](docs/code_navigation.md).

## Installation
Python ≥ 3.10. For the CPU modes (A and B):
```bash
git clone https://github.com/semihay0077-tech/agentic-theorem-proving.git
cd agentic-theorem-proving
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[figures]"                           # editable install (required, see below)
```
The research code reads `configs/` and `results/` relative to the repository, so use an editable install (or
`pip install -r requirements.txt` and `PYTHONPATH=src`); a regular `pip install .` into site-packages is not supported.
Mode C (full experiments) needs an NVIDIA A100, a Lean 4 build and a persistent folder; see
[`docs/reproducibility.md`](docs/reproducibility.md).

## Quick start (CPU only)
```bash
python scripts/demo.py                 # Mode A: one SIMULATED episode per system + a worked M1 decision
python scripts/explain_controller.py --category E6 --system M1_no_cost
```
Mode A uses rule-based stand-ins for Lean and the model; its numbers are **simulated** and say nothing about proving
ability. The controller, actions, prompts, eligibility rules, budget accounting and calibration are the real ones.
Notebook: [`notebooks/01_Quick_Start.ipynb`](notebooks/01_Quick_Start.ipynb).

## Reproducing the published results (CPU only)
```bash
python scripts/analyze_results.py      # Mode B, a few seconds
python scripts/generate_figures.py     # figures into build/figures/
```
`analyze_results.py` recomputes the per-set solve rates, all M1 − B1/B2/B3 and ablation comparisons, exact sign-flip
p-values, Holm corrections, McNemar tests, theorem-clustered bootstrap intervals and anytime curves from
[`results/episodes/episodes.csv.gz`](results/episodes/episodes.csv.gz) with the unchanged final-analysis code, and
compares every value with [`results/summary/stage9_results.json`](results/summary/stage9_results.json)
(6,128 values; expected: 0 mismatches). With the two original result bundles of the reproducibility archive,
`python scripts/analyze_results.py --full --b8b ... --b8c ...` reruns the complete final analysis, including the
integrity audit and action statistics; it reproduces `stage9_results.json` byte for byte.

## Running new experiments (GPU)
Each step is a separate entry point that calls the same library code as the original study (all are resumable and
accept `--drive-root`, `--local-root` and `--dry-run`):

| Step | Script | Runtime |
|---|---|---|
| 1. Environment, pinned Lean E1 + Mathlib build | `scripts/prepare_environment.py` | CPU, hours (once) |
| 2. Benchmark download, statement audit, duplicates, provisional splits | `scripts/prepare_datasets.py` | CPU |
| 3. Mathlib declarations, BM25 index, leakage checks | `scripts/build_retrieval_index.py` | CPU |
| 4. Benchmark finalisation and frozen splits | `scripts/freeze_benchmarks.py` | CPU |
| 5. Real Lean and model integration checks | `scripts/check_integration.py --part lean / gpu` | CPU / A100 |
| 6. Pilot on 40 development problems | `scripts/run_pilot.py` | A100 |
| 7. Calibration freeze and approval record | `scripts/run_calibration.py` | A100 |
| 8. Original 143 test problems: main + ablations, seed 101 | `scripts/run_main.py` (`scripts/run_ablations.py` to resume ablations) | A100 |
| 9. Seeds 202 and 303 | `scripts/run_multiseed.py` | A100 |
| 10. 385-problem extension (frozen afterwards) | `scripts/prepare_extension.py`, `scripts/run_extension.py` | CPU, A100 |
| 11. Statistics, tables, figures | `scripts/analyze_results.py`, `scripts/generate_figures.py` | CPU |

The Colab notebook [`notebooks/02_Reproduce_Experiments_Colab.ipynb`](notebooks/02_Reproduce_Experiments_Colab.ipynb)
runs these scripts with Google Drive persistence. GPU sampling is not bit-reproducible across hardware or software
versions; only a re-run that reuses the recorded call cache reproduces the analysed model outputs exactly.

## Benchmarks
| Benchmark | Original test set | Extension | Total | Source (pinned) |
|---|---:|---:|---:|---|
| miniF2F (test) | 100 | 127 | 227 | DeepSeek-Prover-V1.5 @ `2c4ba911` |
| PutnamBench subset | 43 | 0 | 43 | eth-sri/optimizing-lean-agents @ `e6c78653` (85-problem subset) |
| ProofNet (test) | 0 | 170 | 170 | DeepSeek-Prover-V1.5 @ `2c4ba911` (Lean 4 version) |
| MathOlympiadBench subset | 0 | 88 | 88 | Goedel-LM/MathOlympiadBench @ `1397f5ec` |
| **Total** | **143** | **385** | **528** | 528 × 8 systems × 3 seeds = 12,672 episodes |

**Order of selection matters.** The 143 original test problems were frozen before any test result. The 385 problems
were added **after** the original test runs had been completed and frozen, without changing any method parameter, and were
pre-specified as the primary set for the confirmatory comparison. The combined 528-problem set therefore includes data
seen before the extension was planned and is not confirmatory. The PutnamBench subset was selected by Rögnvaldsson et
al. among problems reported solved by a larger prover, and the MathOlympiadBench subset is limited to statements without
local definitions; neither is representative of its full benchmark. Statements are not redistributed here; the manifest
lists identifiers and SHA-256 statement hashes ([`benchmarks/`](benchmarks/README.md), [`docs/datasets.md`](docs/datasets.md)).
The manuscript calls the original test runs "Stages 7–8B" and the extension "Stage 8C"; these phase labels also
appear in module names and in the `stage` column of the episode table ([`docs/experimental_protocol.md`](docs/experimental_protocol.md)).

## Main results
Lean-verified solve rate (%), mean of seeds 101, 202 and 303, budget 32,768 generated tokens per theorem.

| Set (n) | B1 | B2 | B3 | M1 |
|---|---:|---:|---:|---:|
| Original (143) | 56.88 | 56.88 | 56.88 | 57.11 |
| **New (385), primary set** | 32.38 | 33.16 | 32.29 | **33.42** |
| Combined (528) | 39.02 | 39.58 | 38.95 | 39.84 |
| miniF2F (227) | 75.33 | 75.77 | 75.18 | 74.89 |
| PutnamBench subset (43) | 10.08 | 10.85 | 10.08 | 10.08 |
| ProofNet test (170) | 14.12 | 14.90 | 14.12 | 17.06 |
| MathOlympiadBench subset (88) | 7.58 | 7.95 | 7.58 | 7.95 |

| Comparison | Δ (pp) [95% CI] | Exact p | Holm | Better / worse / equal |
|---|---|---:|---:|---|
| **New 385: M1 − B3 (primary)** | **+1.13 [0.00, 2.42]** | **0.099** | – | 16 / 9 / 360 |
| New 385: M1 − B1 | +1.04 [−0.17, 2.34] | 0.135 | 0.271 | 16 / 10 / 359 |
| New 385: M1 − B2 | +0.26 [−0.69, 1.30] | 0.742 | 0.742 | 11 / 10 / 364 |
| Combined 528: M1 − B3 | +0.88 [−0.06, 1.89] | 0.109 | – | 21 / 14 / 493 |
| ProofNet 170: M1 − B3 (**exploratory**) | +2.94 [1.18, 4.90] | 0.00098 | 0.0039 (4 benchmarks) | 11 / 0 / 159 |

Δ: theorem-level difference averaged over seeds; CI: theorem-clustered bootstrap stratified by benchmark (10,000
resamples); p: two-sided exact sign-flip test. **The primary difference is not statistically significant, and
non-significance is not evidence of equivalence** (the intervals include differences of about 2.4 pp). On the combined
set, M1 used 3.1% fewer tokens per solved theorem (ratio 0.969 [0.938, 1.001]). B3 behaved almost exactly like
independent resampling under its frozen calibration (λ = 10⁻⁶; 9 breakdown sketches against 3,332 attempts), so the primary
contrast is best read as feedback-driven routing versus resampling. The ProofNet benchmark family and its Holm family
were defined after the data were seen; the ProofNet result is secondary and exploratory.

<p align="center"><img src="results/figures/F02_main_results.png" width="80%" alt="Solve rates by system"></p>

## Ablation summary
Ablation − M1, percentage points; Holm over the four ablations within each set.

| Ablation | New 385: Δ (p, Holm) | Combined 528: Δ [95% CI] (p, Holm) |
|---|---|---|
| No cost term | −0.09 (1.000, 1.000) | −0.06 [−0.32, 0.19] (1.000, 1.000) |
| No `REPAIR` | −0.95 (0.127, 0.398) | −1.14 [−2.08, −0.25] (0.019, 0.077) |
| No `RETRIEVE` | −0.95 (0.099, 0.398) | −1.01 [−1.96, −0.13] (0.043, 0.129) |
| No error features | +0.09 (1.000, 1.000) | −0.06 [−0.44, 0.32] (1.000, 1.000) |

Removing `REPAIR` or `RETRIEVE` lowered the solve rate by about 1 pp, but neither effect survives the Holm correction.
The cost term and the error features had no detectable effect, and `REPLAN` produced only one genuinely assembled proof
among M1's 98 `REPLAN` actions.

## Hardware requirements
| Mode | Hardware | Time |
|---|---|---|
| A – demonstration | any CPU, < 1 GB RAM | seconds |
| B – published analyses | any CPU; `--full` about 1.5 GB RAM | seconds; `--full` 5–10 min |
| C – full experiments | NVIDIA A100 (BF16), ≥ 60 GB free disk, Lean E1 build | Mathlib build: hours (once); the recorded test runs: about 29.5 A100-hours (excluding setup, pilot and build) |

Details and the measured runtimes: [`docs/hardware_requirements.md`](docs/hardware_requirements.md).

## Reproducibility and limitations
* **Scientific equivalence of this repository** was verified without new GPU runs: every research file is
  byte-identical to the frozen code (`provenance/frozen_files.sha256`); the agent-code fingerprint, the calibration
  hash and the run keys of all eight systems recomputed from this repository equal those stored in all 12,672
  episode records; the published statistics are reproduced exactly from the saved records.
* Statistical: the primary comparison is not significant; only three seeds; the ProofNet result is exploratory; the
  original and combined sets are not confirmatory; ablation effects do not survive correction.
* Internal: B3 is an adapted re-implementation that degenerated almost to resampling; M1's calibration rests on 58
  development actions with 2 successes; wall-clock limits make a few verification verdicts load-dependent.
* External: one prover, one budget, one hardware class; a pinned Lean 4.9 environment; selected benchmark subsets;
  training contamination of the prover cannot be excluded.

See [`docs/limitations.md`](docs/limitations.md) and [`docs/reproducibility.md`](docs/reproducibility.md).

## Citation
```bibtex
@software{ay_agentic_theorem_proving,
  author = {Ay, Semih},
  title  = {Beyond Binary Routing: Cost-Aware Multi-Action Agentic Theorem Proving in Lean 4},
  note   = {Research code and reproducibility package},
  year   = {2026}
}
```

## License and acknowledgments
**Original implementation.** The code and documentation written for this project (`src/atp/`, `src/atp_repro/`,
`scripts/`, `notebooks/`, `tests/`, `docs/`, `configs/`; the seven PutnamBench header lines in `configs/putnam_headers.json`
are third-party, see below) are offered
under the MIT License ([`LICENSE`](LICENSE)). **The MIT License is proposed and remains subject to final author and
rights-holder approval** ([`docs/licensing.md`](docs/licensing.md)). Derived result files in `results/` and
`benchmarks/` (identifiers, hashes, outcomes, statistics, figures) are covered by the same proposal.

**Third-party materials (separate licences, not redistributed here).** The Goedel-Prover-V2-8B model, Lean 4, Mathlib,
the Lean REPL, vLLM and the benchmarks miniF2F, PutnamBench, ProofNet and MathOlympiadBench keep their own licences and
terms; they are downloaded from their sources at pinned versions. Benchmark statements and model-generated proofs are
not included. Details and verified licence information: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
The baseline B3 adapts the cost-quality router of Rögnvaldsson et al. (arXiv:2606.04883); the proof and repair prompts
follow the Goedel-Prover-V2 templates.

AI assistance in developing this software and its documentation is described in [`docs/ai_assistance.md`](docs/ai_assistance.md).
