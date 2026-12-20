# The M1 multi-action controller

M1 is a **statistically calibrated heuristic controller**. It is not a trained neural policy and not a
reinforcement-learning agent: its probabilities and costs are frequencies estimated once on development data and then
frozen; its modifiers are fixed, hand-set constants. Code: `src/atp/agent/policies.py` (`MultiActionRouter`,
`eligible_actions`, `run_episode`), state in `src/atp/agent/state.py`, calibration in `src/atp/experiment/calibrate.py`,
configuration in `configs/agent.yaml`, frozen values in `results/summary/calibration_frozen.json`
(hash `7800e01c742c0081`, the value bound to every M1 and B3 run key).

## 1. Decision rule (manuscript Eq. 3; Appendix A, Eqs. 4-9)
After every failed candidate, M1 selects

$$a^\ast = \arg\max_{a \in \mathcal{E}(s)} \mathrm{score}(a), \qquad
\mathrm{score}(a) = \frac{\mathrm{gain}(a)}{\mathrm{cost}(a) + 1}, \qquad
\mathrm{gain}(a) = \hat p(a \mid k)\; \gamma^{f(a)}\; \mu_{\mathrm{stag}}(a)\, \mu_{\mathrm{rep}}(a)\, \mu_{\mathrm{ret}}(a)$$

| Symbol | Meaning | Code |
|---|---|---|
| $s$ | state: current candidate and its Lean feedback, failed candidates, action history, remaining budget | `State` |
| $k$ | Lean error category of the current candidate, E1–E10 | `State.category` |
| $\mathcal{E}(s)$ | eligible actions (§3) | `eligible_actions` |
| $\hat p(a\mid k)$ | calibrated success probability of action *a* after category *k* | `cal["p_table"]`, `cal["p_marginal"]` |
| $f(a)$ | number of consecutive failed executions of *a* (most recent first) | `State.consecutive_failures` |
| $\gamma$ | 0.7, history damping | `gamma` |
| $\mu_{\mathrm{rep}}$ | ×1.3 for `REPAIR` right after an *improving* repair; ×0.6 right after a repair that left the *same* error | `boost_progress`, `damp_same_error` |
| $\mu_{\mathrm{ret}}$ | ×1.2 for `RETRIEVE` when *k* = E2 (unknown identifier) | `boost_unknown` |
| $\mu_{\mathrm{stag}}$ | ×1.3 for `REPLAN` when ≥ 3 failed candidates and error diversity < 0.5 | `boost_stagnation` |
| $\mathrm{cost}(a)$ | expected generated tokens: $\bigl(3\,\bar T(a) + \sum \text{observed tokens of } a\bigr) / (3 + \#\text{observations of } a)$ | `MultiActionRouter.cost`, `cost_prior_n = 3` |

"Improving" means the first error moved later in the proof (larger ρ) or fewer errors remain; "same error" means an
identical error hash (`Episode.run`). Error diversity is the share of distinct error messages among all errors of the
failed candidates. With the cost term switched off (ablation `M1_no_cost`), score(a) = gain(a); without error features
(`M1_no_error_features`) the marginal probabilities are used and $\mu_{\mathrm{rep}}$, $\mu_{\mathrm{ret}}$ are 1.

**Ties** are broken by lower cost, then by the fixed order `REPAIR`, `RETRIEVE`, `RETRY`, `REPLAN` (`ORDER`).

## 2. Origin of every parameter
| Parameter | Value | Origin |
|---|---|---|
| $\hat p(a)$ marginal | REPAIR 0.1444, RETRIEVE 0.0459, RETRY 0.0176, REPLAN 0.0154 | **estimated** (development) |
| $\hat p(a\mid k)$ table | 23 entries (e.g. REPAIR\|E3 0.246, REPAIR\|E2 0.120) | **estimated** (development) |
| $\bar T(a)$ | REPAIR 4,934, REPLAN 7,714, RETRY 8,221, RETRIEVE 8,691 tokens | **estimated** (development) |
| priors π, $T_0$ | π = (RETRY 0.15, REPAIR 0.15, RETRIEVE 0.12, REPLAN 0.10); $T_0$ = (6,000; 5,000; 6,000; 14,000) | **fixed** before the pilot (`calibrate.PRIOR`) |
| shrinkage weights | 2 (marginal, mean tokens), 5 (table), 3 (cost in the episode) | **fixed** |
| γ, ×1.3, ×0.6, ×1.2, ×1.3 | see §1 | **fixed heuristics** (`configs/agent.yaml`) |
| eligibility limits | repair depth < 3, ≤ 4 RETRIEVE, ≤ 3 REPLAN, REPLAN after ≥ 2 failures | **fixed** |
| budget, caps, minimum call | 32,768; 16,384 / 12,288 / 16,384 / 8,192 / 8,192; 1,024 | **fixed** (pilot measurements, before any test output) |
| B3 logistic model | intercept −3.154, β = (0.135, 0.477, −0.037) on standardised features | **learned** (logistic regression, 900 development rows) |
| B3 λ | 10⁻⁶ | **selected** by replaying development attempts over a grid |

Nothing in M1 is learned by gradient descent; the only fitted model is B3's logistic regression, which belongs to the
baseline. All parameters were frozen on 14 December 2026 from 40 development (pilot) problems, before any test output.

## 3. Eligibility (`eligible_actions`, manuscript Table IX)
No action is eligible when fewer than `min_call_tokens` = 1,024 tokens remain. Otherwise, for the configured actions:

| Action | Condition |
|---|---|
| `REPAIR` | the candidate has code, its category is not E8 (no code) or E9 (rejected), and its repair depth is < 3 |
| `RETRIEVE` | fewer than 4 `RETRIEVE`s so far, and BM25 returns at least one declaration not shown before |
| `REPLAN` | at least 2 failed candidates, and fewer than 3 `REPLAN`s |
| `RETRY` | always |

## 4. How the probabilities were calibrated (`calibrate.m1_tables`)
The `EXPLORE` system chose uniformly among eligible actions on development problems. Every routed action after the
shared first attempt (with at least one model call, not cut by the budget) is a trial with success = "the action
produced a verified proof". With $N(a)$ trials and $S(a)$ successes:

$$p_{\mathrm{marginal}}(a) = \frac{S(a) + 2\pi(a)}{N(a) + 2}, \qquad
p_{\mathrm{table}}(a\mid k) = \frac{S(a,k) + 5\,p_{\mathrm{marginal}}(a)}{N(a,k) + 5}, \qquad
\bar T(a) = \frac{\sum \mathrm{tokens} + 2\,T_0(a)}{N(a) + 2}$$

Observed: RETRY 0/15, REPAIR 1/7, RETRIEVE 1/25, REPLAN 0/11, i.e. **58 actions with 2 successes**. Check:
$p_{\mathrm{marginal}}(\mathrm{REPAIR}) = (1 + 2\cdot0.15)/(7+2) = 0.1444$. Pairs (a, k) never observed fall back to the
marginal value. These estimates are very uncertain; the shrinkage keeps them close to the priors.

## 5. How error categories affect decisions
Categories come from the Lean messages (`src/atp/lean/messages.py`, `verify.py`): E1 syntax, E2 unknown identifier,
E3 type mismatch, E4 missing instance, E5 unsolved goals, E6 tactic failure, E7 timeout, E8 no complete code,
E9 rejected by safety checks, E10 other. They enter in four places: the table $\hat p(a\mid k)$; the `RETRIEVE` boost on
E2; `REPAIR` eligibility (not on E8/E9); and the `RETRIEVE` mode (repair prompt for local E2/E4/E6 errors with
ρ ≥ 0.5, else a fresh-proof prompt).

## 6. Worked example with the actual implementation
`python scripts/explain_controller.py --category E2` builds the state after a failed shared first attempt and asks the
real `MultiActionRouter` for its scores. Lean and the model are simulated, so only the error category and the
first-attempt token count are artificial; the configuration, calibration and arithmetic are the frozen ones.

```text
System M1: shared first attempt failed with category E2 (it used 186 simulated tokens).
Eligible actions: RETRY, REPAIR, RETRIEVE; not eligible: REPLAN
  RETRY     p = 0.01471 (p_table[RETRY|E2]); m = 0.7 [gamma^1 (consecutive failures of RETRY)]; gain = 0.010294
            cost = (3 x 8221.2 + 186) / (3 + 1) = 6212.4;  score = gain/(cost+1) = 1.657e-06
  REPAIR    p = 0.12037 (p_table[REPAIR|E2]); m = 1 [gamma^0 (consecutive failures of REPAIR)]; gain = 0.120370
            cost = (3 x 4934.4 + 0) / (3 + 0) = 4934.4;  score = gain/(cost+1) = 2.439e-05
  RETRIEVE  p = 0.04593 (p_marginal[RETRIEVE]); m = 1 [gamma^0 (consecutive failures of RETRIEVE)] x 1.2 [boost_unknown (RETRIEVE on E2)]; gain = 0.055111
            cost = (3 x 8691.1 + 0) / (3 + 0) = 8691.1;  score = gain/(cost+1) = 6.340e-06
Chosen: REPAIR (highest score; ties -> lower cost, then REPAIR, RETRIEVE, RETRY, REPLAN)
```
`REPLAN` is not eligible because only one candidate has failed. The shared first attempt counts as a failed `RETRY`,
so `RETRY` is damped by γ¹ and its cost estimate includes the observed 186 tokens. `REPAIR` wins because it has both
the highest calibrated probability and the lowest expected cost; this is why M1 chose `REPAIR` in 72.5% of its routed
actions and in 99.0% of the cases in which `REPAIR` was eligible. The test `tests/test_repository.py::Controller`
checks that this decomposition equals the router's own numbers.

## 7. Stopping (`run_episode`)
The episode ends when a candidate is verified; when fewer than 1,024 tokens remain (and no assembly is pending); after
64 actions; when no action is eligible; or after 6 consecutive actions without new tokens.

## 8. B3, the adapted binary router (`BinaryRouter`)
For the current target (the theorem, or an open lemma of a validated breakdown), B3 attempts again during a hot start
of 2 attempts and afterwards if $q(s) - \lambda\,c(s) \ge 0$; otherwise it abandons the target and requests a new
breakdown (`SKETCH`, then `LEMMA` attempts, then `ASSEMBLE`). $q = \sigma(\beta_0 + \sum_j \beta_j z_j)$ on standardised
features (normalised proof similarity, error diversity, 1/attempts); $c$ is the mean generated tokens per attempt on
the target. After 4 breakdowns B3 keeps attempting. With λ = 10⁻⁶ and q ≈ 0.04 the attempt condition almost always
holds, so B3 behaved almost exactly like B1 (9 sketches against 3,332 attempts). B3 is an adaptation of the published
router to this shared environment, not the authors' implementation.

## 9. Limitations of the controller
* The calibration rests on 58 development actions with 2 successes; the probabilities are highly uncertain.
* The modifiers are hand-set, not tuned or learned; the proposal's learned value model was not trained.
* Under this calibration the most probable action (`REPAIR`) is also the cheapest, so the cost term cannot change the
  ranking much; its ablation therefore had no detectable effect. Testing cost-awareness needs a regime where cheap and
  accurate actions disagree.
* The categories are coarse (first error only) and derived from message patterns.
