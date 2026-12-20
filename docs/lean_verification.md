# Lean environment and formal verification

## Pinned environment (`configs/lean_envs.yaml`, environment "E1")
| Component | Pin |
|---|---|
| Toolchain | `leanprover/lean4:v4.9.0-rc1` |
| Mathlib | `xinhjBrant/mathlib4` @ `2f65ba7f1a9144b20c8e7358513548e317d26de1` (the Mathlib fork of the Goedel-Prover-V2 / DeepSeek-Prover-V1.5 evaluations) |
| REPL | `xinhjBrant/repl` @ `3334a97b268ecc67beb36a75787f7e831208a724` |
| Header | `import Mathlib`, `import Aesop`, `set_option maxHeartbeats 0`, `open BigOperators Real Nat Topology Rat` (problem-specific official `open` lines for seven PutnamBench statements, `configs/putnam_headers.json`) |

The versions are deliberately old: they are the environment in which the prover was trained and evaluated. Do not
upgrade them to ease installation; results in another environment are not comparable. `atp.pipeline.step_lean_setup`
clones the pinned commits, checks the expected toolchain and REPL revisions (a mismatch aborts), builds Mathlib in
checkpointed chunks and stores the build as a checksummed artifact (`lean_E1_final`).

## Verification of a candidate (`src/atp/lean/verify.py`)
1. **Source checks** on the model's code: no `sorry`, `admit`, `native_decide`, `ofReduceBool`, axioms, macros, meta
   commands or options; exactly one theorem with the benchmark name and a `:= by` proof (E8/E9/E1 otherwise).
2. The **benchmark statement is inserted verbatim**; the model's own copy of the statement is discarded.
3. **T1:** elaboration in a persistent REPL worker (`HeaderRepl`, `ReplPool`) with the header pre-loaded, followed by
   `#print axioms`; time limit 90 s. Errors give the category (E1–E10) and ρ, the relative position of the first error.
4. **T2:** a fresh `lean` process compiles the complete file (authorised header, a reference copy of the statement
   closed by `sorry`, the candidate); a meta-level check requires that the proved constant is a theorem whose type
   equals the reference type; time limit 400 s, two in parallel.
5. Accepted only if both stages pass, the only `sorry` is the reference statement's, and the axioms are within
   {`propext`, `Classical.choice`, `Quot.sound`}. Helper lemmas are part of the same file.

**Robustness.** REPL workers are recycled after 150 checks and restarted after crashes or timeouts (`repl.py`,
`pool.py`); a crashed check is an infrastructure failure, not a model failure, and the episode is retried
(`FAILED_INFRA`). One candidate (`matholympiad/Imo1982P4`, seed 101) crashed the REPL in four runs; no system solved
that theorem and excluding it changes no p-value. Verdicts close to the time limits can depend on machine load: one
identical first attempt was verified by seven systems and timed out in one ablation run.

## Original verification versus the later offline audit
* **During the experiments** every candidate was verified online by T1 + T2 as above; the episode's `solved` flag is
  this verdict.
* **The final integrity audit** (`src/atp_repro/stage9/stage9_analysis.py`, function `integrity`) did not run Lean.
  It re-read every raw record and checked completeness, run keys, token accounting, that every accepted proof contains
  the benchmark statement verbatim, ends with a verified action and contains no `sorry`, `admit`, `native_decide` or
  axiom declaration, and that the accepted-proof files match the solved episodes.
* **Re-verifying the accepted proofs in Lean** is possible with the same verifier and the E1 build
  (`atp.lean.verify.Verifier.check_parts` / `check_output`), using the accepted proofs from the reproducibility archive.
  It was not repeated for this repository.
