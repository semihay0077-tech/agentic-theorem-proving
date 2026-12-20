# Results

| Path | Content | Origin |
|---|---|---|
| `summary/stage9_results.json` | every statistic of the final analysis (sets, comparisons, curves, actions, router, integrity) | final analysis (`src/atp_repro/stage9/`), unchanged |
| `summary/calibration_frozen.json` | the frozen M1 tables and B3 model (hash `7800e01c742c0081`) | pilot calibration, frozen 2026-12-14 |
| `summary/experiment_approval.json` | approval record binding scope, calibration hash, code fingerprint, backend, GPU class and splits (identical for the original test runs and the extension) | study records |
| `episodes/episodes.csv.gz` | one row per episode (12,672): stage, system, seed, problem, solved, first-attempt solved, stop reason, generated and prompt tokens, calls, cached calls, run key | exported from the result bundles' episode tables without proofs or model text |
| `tables/*.csv`, `tables/publication_tables.md` | the final tables | final analysis, unchanged |
| `figures/F01–F11*.{pdf,png}` | the final figures; `F12_architecture_flowchart.pdf` | final analysis / manuscript |

Everything here is regenerated and checked by `python scripts/analyze_results.py` (and `--full` with the result
bundles) and `python scripts/generate_figures.py`. The primary comparison is not statistically significant; the
ProofNet result is exploratory (see the main README).
