# Protocol Deviations

All entries were decided before any model was run. None depends on model performance. Paths such as `reports/…` and
`datasets/…` refer to the experiment workspace created by the pipeline; they are not part of this repository.

## PD-01 — Environment E1 without an E2 audit (final; decided 2026-12-13)
- **Original rule:** if any statement fails in E1, also audit E2 and adopt the environment with more elaborating statements; ties go to E1.
- **Deviation:** E1 is kept; **E2 was never built or run**.
- **Evidence:** the pinned E1 and E2 commits have identical Mathlib sources (they differ in the toolchain and helper-package files only). The executed diagnostic (`reports/putnam_open_diagnostic_E1.json`) shows that all six failing Putnam statements elaborate in E1 with their official `open` line, so the header was the cause.
- **Limitation:** that E2 would tie is an inference from the sources, not a measurement.

## PD-02 — Problem-specific headers for seven PutnamBench statements (decided 2026-12-13 for six)
- **Rule:** for these problems only, the shared `open` line is *replaced* by the official one (`trishullab/PutnamBench @ 5fb50bb`). Theorem text is byte-identical. The header is used in prompts, retrieval queries, verification and by every system.
- **Six adopted:** test `1963_b1`, `1997_b2`; development `1985_a3`, `1988_a2`, `1995_b4`, `2006_b5`. In `1995_b4`, `Rat` is not opened, so `sqrt` is unambiguous.
- **Seventh, found on 2026-12-13:** development problem `1971_b2`. It elaborated with the shared header only because Lean auto-bound `univ` as an arbitrary set variable, so its meaning was wrong. The same rule is applied. Not a test problem.
- **Checks in the real Lean before freezing:** elaboration with `autoImplicit false`; the intended constants occur in the elaborated type (e.g. `Polynomial.C`, `Real.sqrt`, `Set.univ`) and wrong ones do not; for all 85 Putnam statements, the type under the authorised header is compared with the type under the official header.
- **Records:** the original audit file is unchanged; results are in `datasets/audit/supplementary_E1_*.jsonl`.
- **Comparability:** Rögnvaldsson et al. use the shared header for all 85 problems. Results on the two affected *test* problems (`header_origin = official_putnambench_open`) must be marked in every table.

## PD-03 — New exclusion rule R3: auto-bound identifiers
Statements that elaborate only because an undeclared identifier is auto-bound are excluded ("unresolved semantic ambiguity"). Expected to affect only statements already excluded in the review below; anything else stops the finalization before freezing.

## Review of the 19 miniF2F-test items (review policy adopted 2026-12-13)
Two kept, 17 excluded; reasons per item in `configs/review_decisions.json`. Kept: `amc12a_2021_p18`, `amc12b_2002_p4` (`a /. b` instead of `a / b`; the equality is checked in Lean, otherwise they are excluded too). The miniF2F test pool has 227 problems, from which the pre-registered procedure draws 100.

## Implementation choices that differ from the original design
| Topic | Design | Implemented | Reason |
|---|---|---|---|
| Budget | 4K/8K/16K (provisional) | pilot 32,768 per problem; caps 16,384 (proof), 12,288 (repair), 8,192 (sketch, lemma) | The model's native output is long; final values are fixed from pilot measurements |
| Sampling | to be decided on development data | temperature 1.0, top-p 0.95 | Official pipeline setting; no separate temperature study because of the deadline |
| Sketch closing step | no gap allowed | a failing closing step becomes one more lemma | Matches the routed top-level target of the reference router; used by M1 and B3 alike |
| Sketch source | explicit `sorry` claims | complete `have` proofs written by the model are also opened as lemmas | Keeps the model's own decomposition when it ignores the skeleton format |
| B3 start | breakdown after the first failure | the theorem itself is also a routed target; after 4 breakdowns attempts continue | Keeps B3 competitive: with λ = 0 it equals B1, and no budget is left unused |
| B3 λ | online selection | replay on recorded development attempts | As in the reference (offline simulation); affordable |
| Random numbers | shared first attempt only | identical prompt, position and seed give the identical call in all systems | Paired comparison; saves GPU time |
