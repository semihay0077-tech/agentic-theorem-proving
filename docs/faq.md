# Anticipated technical questions

**Is M1 a learned policy?** No. It is a calibrated heuristic: probabilities and costs are smoothed frequencies from 58
development actions, modifiers are fixed constants, and nothing is trained by gradient descent (`docs/controller.md`).

**Why did M1 almost always choose REPAIR?** Under the frozen calibration, REPAIR has the highest calibrated success
probability and the lowest expected cost, so it maximises success per token whenever it is eligible (99.0% of those cases).

**Why does B3 behave like B1?** With λ = 10⁻⁶ and q ≈ 0.04, q − λc is almost always ≥ 0, so B3 keeps attempting the
theorem; it requested only 9 breakdowns against 3,332 attempts, and its outcomes equal B1's on the original 143 and on
ProofNet. This is a property of the replay-selected calibration, reported as a limitation.

**Is the comparison fair?** All systems share the prover, verifier, prompts, first attempt, random numbers and budget;
every generated token is charged, including shared (cached) calls. Differences come only from the routing decision.

**Why is the primary result not significant although it is positive in all seeds?** The per-theorem differences are
few (16 better, 9 worse, 360 equal theorems). The exact sign-flip test on theorem-level sums gives p = 0.099 and the
interval [0.00, 2.42] pp touches zero. Seeds are repeated measurements of the same theorems, not independent problems.

**Why is ProofNet only exploratory?** The benchmark-level family and its Holm correction were added in the final
analysis after the data were seen. The result (11 better, 0 worse; Holm p = 0.0039) motivates a pre-registered test on
an independent undergraduate-level benchmark.

**Could a proof be accepted wrongly?** Acceptance requires the verbatim benchmark statement, REPL elaboration without
errors or `sorry`, an independent compilation with type equality to a reference copy, and only the three standard
axioms. The final integrity audit re-checked all 4,981 accepted proofs offline for the statement, the final verified action and
forbidden tokens.

**Can I reproduce the numbers without a GPU?** Yes. `python scripts/analyze_results.py` recomputes every statistic from
the saved records in seconds and checks it against the archived results; `--full` reruns the complete final analysis.

**Can I reproduce the model outputs?** Only with the recorded call cache. Without it, GPU sampling is not deterministic
across hardware and software versions; a new run gives new samples.

**How do I know this repository is the code that produced the results?** The agent-code fingerprint, the calibration
hash and the run keys of all eight systems recomputed from this repository equal those in the approval record and in
all 12,672 episode records (`tests/test_repository.py::RunIdentity`); every research file is byte-identical to the
frozen code (`provenance/frozen_files.sha256`).

**Why are statements and proofs not in the repository?** They are third-party benchmark content and model outputs;
the repository lists identifiers and statement hashes, and the full records are in the separate reproducibility archive.

**Why Lean 4.9 and not a current Lean?** It is the environment of the prover's own evaluation; changing it would change
which statements elaborate and which library names exist. It is a limitation for external validity.

**Were the 528 problems chosen in advance?** No. The 143 original test problems were frozen before any test result;
the 385 problems were added after the original test runs were complete and frozen, with unchanged method parameters, and the
primary comparison was pre-specified on them. The combined set is reported but is not confirmatory.
