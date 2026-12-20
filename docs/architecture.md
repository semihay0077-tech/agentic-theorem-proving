# Architecture

![Agent architecture](images/architecture.png)

## Packages
| Package | Role | Main files |
|---|---|---|
| `atp.agent` | episode state, features, the four actions, decomposition, prompts, policies (B1, B2, B3, M1, EXPLORE) | `state.py`, `features.py`, `actions.py`, `decompose.py`, `prompts.py`, `policies.py`, `search.py` |
| `atp.lean` | pinned toolchain, REPL process, worker pool with recovery, verifier, message taxonomy, environment snapshots | `toolchain.py`, `repl.py`, `pool.py`, `verify.py`, `messages.py`, `snapshots.py` |
| `atp.retrieval` | Mathlib declaration corpus, BM25 index, leakage checks | `corpus.py`, `bm25.py`, `leakage.py` |
| `atp.model` | generation interfaces; vLLM server backend and Transformers fallback with pinned installation | `interfaces.py`, `backends.py` |
| `atp.datasets` | pinned sources, loaders, Lean statement audit, corrections cross-check, duplicates, splits | `sources.py`, `loaders.py`, `audit.py`, `corrections.py`, `dedup.py`, `splits.py` |
| `atp.experiment` | `Lab` (runner with run keys, resumable part store, call cache), calibration, integration checks, pilot, test-run drivers, analysis, reports | `runner.py`, `store.py`, `calibrate.py`, `integration.py`, `stage7.py`, `stage8.py`, `stage8c*.py`, `multiseed.py`, `analysis.py`, `report.py` |
| `atp` (top level) | benchmark-preparation pipeline, workspace, configuration, artifact store, integrity helpers, provenance, status tracker | `pipeline.py`, `stage2_final.py`, `config.py`, `artifacts.py`, `integrity.py`, `provenance.py`, `status.py`, `eventlog.py` |
| `atp_repro` | reproducibility layer of this repository (does not modify `atp`) | `published.py`, `demo.py`, `mock.py`, `controller_example.py`, `session.py`, `stage9/` |

The module names of the research code were kept although some differ from a textbook layout (for example, all four
actions live in `agent/actions.py`, and the test-run drivers are the separate modules `stage7.py`, `stage8.py` and `stage8c*.py`). Splitting or renaming them
would change the code fingerprint that is part of every run key and of the status records of the benchmark-preparation phase, and would make the
repository differ from the code that produced the results. `docs/code_navigation.md` maps concepts to files.

## Data flow of one experiment
```mermaid
flowchart TD
    subgraph Prep[Environment and benchmarks, CPU]
      L[Lean E1 + Mathlib build] --> A[statement audit]
      D[pinned benchmark sources] --> A --> DD[duplicates] --> SP[frozen splits]
      L --> X[declaration extraction] --> I[BM25 index] --> LK[leakage checks]
    end
    subgraph Pilot[Integration, pilot and calibration]
      IC[real Lean and GPU checks] --> P[pilot on development problems] --> CAL[calibration + approval]
    end
    subgraph Runs[Test runs, A100]
      M[main: B1 B2 B3 M1] --> AB[ablations] --> MS[seeds 202, 303] --> EX[385-problem extension]
    end
    SP --> IC
    I --> IC
    CAL --> M
    EX --> S9[Integrity audit + statistics, CPU]
```

## Records and identity
Each episode record stores the system, seed, problem, budget, the full action history with every model call (cache
key, granted and generated tokens), the verification verdicts and a **run key**. The run key is a fingerprint of the
agent code (10 files), the system configuration, the verifier settings, the calibration (for M1 and B3), the model
backend description, the GPU class and the frozen split fingerprint. Records are written to checksummed, append-only
part files; a resumed run keeps only finished records whose run key matches. Identical model calls (same prompt,
position and seed) are generated once, cached, and charged to every system that uses them.
