# Code navigation: from the manuscript to the source

| Manuscript | Concept | Source |
|---|---|---|
| §III, Eq. (2) | episode, budget B = 32,768, stopping, target quantity Δ | `atp/agent/policies.py::run_episode`, `atp/agent/state.py::Budget`; Δ in `atp_repro/stage9/stage9_analysis.py::compare` |
| §III Verification | T1 REPL + T2 compile, statement identity, axioms | `atp/lean/verify.py` (`Verifier.check_output`, `check_parts`, `ALLOWED_AXIOMS`), `atp/lean/pool.py`, `atp/lean/repl.py` |
| §IV State | candidate, feedback (category k, n errors, goals, ρ), failures, history | `atp/agent/state.py` (`State`, `Candidate`, `ActionRecord`), `atp/lean/verify.py::Feedback` |
| §IV Error taxonomy E1–E10 | categories from Lean messages | `atp/lean/messages.py::categorize_error`, rejection codes in `verify.py` |
| §IV Actions | RETRY, REPAIR, RETRIEVE, REPLAN | `atp/agent/actions.py` (`_retry`, `_repair`, `_retrieve`, `_replan`), `atp/agent/decompose.py`, `atp/agent/prompts.py`, `atp/retrieval/bm25.py` |
| §IV Eq. (3), App. A Eqs. (4)–(9) | score, gain, modifiers, cost, ties | `atp/agent/policies.py::MultiActionRouter` (`gain`, `cost`, `scores`, `step`, `ORDER`) |
| App. A Table IX | eligibility | `atp/agent/policies.py::eligible_actions`, `configs/agent.yaml` |
| App. A Eqs. (10)–(12) | calibration | `atp/experiment/calibrate.py::m1_tables`, `PRIOR`; frozen values `results/summary/calibration_frozen.json` |
| App. A Eq. (13), §V B3 | binary router, logistic q, λ | `atp/agent/policies.py::BinaryRouter`, `logistic`; `atp/agent/features.py`; `calibrate.py::fit_logistic`, `select_lambda` |
| App. A Algorithm 1 | M1 episode loop | `policies.py::run_episode` + `MultiActionRouter.step` |
| §V Systems, ablations | system definitions | `configs/agent.yaml` (`systems`), `atp/experiment/runner.py::Lab.system_cfg` |
| §V Shared conditions | caps, sampling, shared first attempt, common random numbers, call sharing | `configs/agent.yaml` (`common`), `atp/agent/actions.py::call_seed`, `Episode.call`, `atp/experiment/store.py::CachedGenerator` |
| §V Benchmarks, Table I | sources, audit, duplicates, splits, extension rules | `configs/datasets.yaml`, `atp/datasets/*`, `atp/pipeline.py`, `atp/stage2_final.py`, `atp/experiment/stage8c_data.py`; `benchmarks/` |
| §VI Statistics | exact sign-flip, bootstrap, Holm, McNemar | `atp_repro/stage9/stage9_analysis.py` (`p_sign_flip`, `Boot`, `holm`, `mcnemar`, `compare`) |
| §VII Integrity | completeness, run keys, token accounting, acceptance checks | `stage9_analysis.py::integrity`; run keys `atp/experiment/runner.py::Lab.run_key` |
| §V Fig. 2; §VIII–IX Tables II–VIII, Figs. 3–12; App. B Fig. 13 | results | `results/summary/stage9_results.json`, `results/tables/`, `results/figures/`; `atp_repro/stage9/stage9_figures.py` |
| Reproducibility statement | software environment | `atp/model/backends.py` (model revision, vLLM pins), `configs/lean_envs.yaml` |

Drivers by study phase (defined in `docs/experimental_protocol.md`): Stage 2 `atp/pipeline.py`, `atp/stage2_final.py`; Stages 3–5 `atp/experiment/integration.py`;
pilot `atp/experiment/runner.py::run_pilot`; Stage 7 `atp/experiment/stage7.py`; Stage 8B `stage8.py`, `multiseed.py`;
Stage 8C `stage8c.py`, `stage8c_data.py`, `stage8c_stats.py`.
