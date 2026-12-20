# The four actions

All actions are methods of `Episode` in `src/atp/agent/actions.py` and are shared by every system that enables them.
Prompts are in `src/atp/agent/prompts.py`: the proof and correction prompts follow the official Goedel-Prover-V2
templates; `RETRIEVE` and `REPLAN` add to them. Model calls go through `Episode.call`, which grants
`min(cap, remaining budget, context room)` tokens, uses the common-random-number seed `call_seed(problem, run seed,
kind, position, prompt hash)` and charges the **generated tokens actually returned**, including calls served from the
shared cache. Every action ends with the same verification (`docs/lean_verification.md`) and appends one
`ActionRecord` (tokens, calls, category before/after, success, reason, details).

| | `RETRY` | `REPAIR` | `RETRIEVE` | `REPLAN` |
|---|---|---|---|---|
| Purpose | fresh, independent whole proof | targeted correction of the current candidate | add library knowledge | decompose into lemmas |
| Eligible (M1) | always | candidate has code; category not E8/E9; repair depth < 3 | < 4 `RETRIEVE`s; ≥ 1 new BM25 hit | ≥ 2 failed candidates; < 3 `REPLAN`s |
| Input | theorem statement and header | current candidate, its Lean errors (≤ 8 messages) and open goals | BM25 query from the statement, unknown identifiers and goal constants; top-5 unseen declarations | statement, summary of recent failure categories |
| Prompt | `proof_prompt` | `repair_prompt` (shortened in 3 levels to fit 10,000 prompt tokens; else a fresh proof) | `repair_prompt` with lemmas if the error is local (E2/E4/E6, ρ ≥ 0.5), else `proof_prompt` with lemmas | `sketch_prompt` (≤ 5 claims), then `proof_prompt` per lemma |
| Cap per call | 16,384 | 12,288 | 16,384 | 8,192 (sketch) / 8,192 (each lemma) |
| Verification | full T1 + T2 | full T1 + T2 | full T1 + T2 | sketch validated in Lean; lemmas checked; assembled proof: full T1 + T2 |
| Success | verified proof | verified proof | verified proof | verified assembled proof (or the sketch itself is a complete proof) |
| Typical failure | new candidate with an error | same error (depth + 1, "no_change") or a new error | nothing retrieved; error after use | invalid sketch, unprovable lemma, budget, assembly failed |

**Repair depth.** A repair whose body is unchanged increments the candidate's depth; a new candidate inherits depth + 1.
**REPLAN details** (`src/atp/agent/decompose.py`): the sketch's `sorry` gaps (and `have` blocks written in full) become
separate lemma goals with explicit binders; each lemma gets up to 2 attempts; an unfinished decomposition can be
resumed for up to 2 rounds; a failing closing step becomes one more lemma. B3 uses the same primitives as separate
target-level actions (`SKETCH`, `LEMMA`, `ASSEMBLE`).

**Outcomes in the study** (M1, all 528 theorems × 3 seeds, after the shared first attempt): `REPAIR` 72.5% (3,357),
`RETRIEVE` 25.3% (1,169), `REPLAN` 2.1% (98), `RETRY` 0.1% (5). Of the 98 `REPLAN`s, 70 produced invalid sketches,
12 had an unprovable lemma, 13 ran out of budget and 3 succeeded; only 1 was genuinely assembled from separately proved
lemmas (the other 2 sketches were already complete proofs).
