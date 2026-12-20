"""Systems: B1, B2, B3, M1 (with ablation switches), EXPLORE (random actions, calibration only) and POOL.

All systems share the episode, prompts, verifier, budget and first attempt; they differ only in the decisions below.
A policy's `step(episode)` performs one action and returns False when it has nothing left to do."""
from __future__ import annotations

import hashlib
import math

from . import decompose as D
from .actions import Episode, OutOfBudget
from .features import attempt_features
from .state import ACTIONS, REPAIR, REPLAN, RETRIEVE, RETRY

ORDER = [REPAIR, RETRIEVE, RETRY, REPLAN]


class Policy:
    name = "base"

    def __init__(self, cfg: dict, calibration: dict | None = None):
        self.cfg, self.cal = cfg, calibration or {}

    def step(self, ep: Episode) -> bool:
        raise NotImplementedError


class IndependentSampling(Policy):
    """B1: fresh whole proofs until the budget is used."""
    name = "B1"

    def step(self, ep):
        ep.run(RETRY)
        return True


class FixedRetryRepair(Policy):
    """B2: the official Goedel-Prover-V2 self-correction pattern: one sample, two corrections, repeated."""
    name = "B2"
    SCHEDULE = (REPAIR, REPAIR, RETRY)

    def step(self, ep):
        a = self.SCHEDULE[(len(ep.s.history) - 1) % 3]
        if a == REPAIR and not (ep.s.candidate and ep.s.candidate.has_code):
            a = RETRY                                  # nothing to repair
        ep.run(a)
        return True


def eligible_actions(ep: Episode, cfg: dict) -> list[str]:
    s, c = ep.s, ep.s.candidate
    out = []
    if not ep.can_call():
        return out
    for a in ACTIONS:
        if a not in cfg["actions"]:
            continue
        if a == REPAIR and not (c and c.has_code and c.feedback.category not in ("E8", "E9") and c.depth < cfg["max_repair_depth"]):
            continue
        if a == RETRIEVE and s.count(RETRIEVE) >= cfg["max_retrieve"]:
            continue
        if a == RETRIEVE and not ep.new_lemmas():
            continue
        if a == REPLAN and not (len(s.failed) >= cfg["replan_after_failures"] and s.count(REPLAN) < cfg["max_replan"]):
            continue
        out.append(a)
    return out


class MultiActionRouter(Policy):
    """M1: argmax of (calibrated success probability x heuristic modifiers) / expected generated tokens."""
    name = "M1"

    def gain(self, a: str, s) -> float:
        c, k = self.cfg, s.category if self.cfg["use_error_features"] else None
        p = self.cal["p_table"].get(f"{a}|{k}", self.cal["p_marginal"][a]) if k else self.cal["p_marginal"][a]
        m = c["gamma"] ** s.consecutive_failures(a) if c["use_history"] else 1.0
        if c["use_history"] and a == REPLAN and len(s.failed) >= 3 and s.error_diversity() < 0.5:
            m *= c["boost_stagnation"]
        if c["use_error_features"]:
            last = s.last(REPAIR)
            if a == REPAIR and last is s.history[-1]:
                m *= c["boost_progress"] if last.improved else c["damp_same_error"] if last.same_error else 1.0
            if a == RETRIEVE and k == "E2":
                m *= c["boost_unknown"]
        return p * m

    def cost(self, a: str, s) -> float:
        obs, n0 = s.observed_tokens(a), self.cfg["cost_prior_n"]
        return (n0 * self.cal["mean_tokens"][a] + sum(obs)) / (n0 + len(obs))

    def scores(self, ep, actions) -> dict:
        out = {}
        for a in actions:
            g, c = self.gain(a, ep.s), self.cost(a, ep.s)
            out[a] = {"gain": round(g, 6), "cost": round(c, 1), "score": g / (c + 1.0) if self.cfg["cost_aware"] else g}
        return out

    def step(self, ep):
        el = eligible_actions(ep, self.cfg)
        if not el:
            return False
        sc = self.scores(ep, el)
        a = min(el, key=lambda x: (-sc[x]["score"], sc[x]["cost"], ORDER.index(x)))
        ep.run(a).detail["router"] = sc
        return True


class RandomActions(Policy):
    """EXPLORE: uniform over eligible actions. Development data only; gives every action calibration data."""
    name = "EXPLORE"

    def step(self, ep):
        el = eligible_actions(ep, self.cfg)
        if not el:
            return False
        h = hashlib.sha256(f"explore|{ep.s.goal.name}|{ep.s.seed}|{len(ep.s.history)}".encode()).digest()
        ep.run(el[h[0] % len(el)])
        return True


def logistic(model: dict, f: list[float]) -> float:
    if model["type"] == "constant":
        return model["value"]
    z = model["intercept"] + sum(w * (x - m) / s for w, x, m, s in zip(model["coef"], f, model["mean"], model["scale"]))
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))


class BinaryRouter(Policy):
    """B3: adapted from the cost-quality router of Rognvaldsson et al. (arXiv:2606.04883, CostQualityPolicy).

    For the current target the router chooses Attempt (a fresh proof, no feedback) if q(s) - lambda * c(s) >= 0, after
    `hot_start` forced attempts; otherwise it abandons the target and requests a new breakdown. q is the logistic
    model on [normalized similarity, error diversity, 1/attempts]; c is the running mean of generated tokens on the
    target. Targets are the theorem itself and the lemmas of a validated breakdown.
    Adaptations: the breakdown comes from the shared prover (same module as M1's REPLAN), cost is generated tokens, and
    once `max_breakdowns` is reached the router keeps attempting the theorem, so no budget is left unused."""
    name = "B3"

    def __init__(self, cfg, calibration=None):
        super().__init__(cfg, calibration)
        self.top = {"codes": [], "errors": [], "tokens": []}
        self.lemmas: dict[str, dict] = {}
        self.breakdowns = 0
        self.synced = 0

    def decide(self, t: dict, all_tokens: list[int], lam: float) -> tuple[bool, dict]:
        n = len(t["tokens"])
        if n < self.cfg["hot_start"]:
            return True, {"hot_start": True, "n": n}
        f = attempt_features(t["codes"], t["errors"])
        q, c = logistic(self.cal["b3_model"], f), sum(t["tokens"]) / n if n else sum(all_tokens) / max(1, len(all_tokens))
        return q - lam * c >= 0, {"q": round(q, 5), "c": round(c, 1), "lambda": lam, "features": [round(x, 4) for x in f]}

    def _record(self, t: dict, parts, fb, tokens: int) -> None:
        t["codes"].append(f":= by\n{parts.body}" if parts else None)
        t["errors"].append([e["data"] for e in fb.errors])
        t["tokens"].append(tokens)

    def step(self, ep):
        s, lam = ep.s, self.cal["b3_lambda"]
        if self.synced == 0:                                   # the shared first attempt is attempt 1 on the theorem
            self.synced = 1
            self._record(self.top, s.candidate.parts, s.candidate.feedback, s.history[0].tokens_out)
        if s.decomposition and s.decomposition.open_targets:
            tgt = s.decomposition.open_targets[0]
            t = self.lemmas.setdefault(tgt.goal.name, {"codes": [], "errors": [], "tokens": []})
            go, why = self.decide(t, self.top["tokens"], lam)
            if not go:
                s.decomposition = None                          # Terminate: discard this breakdown
                s.history[-1].detail["terminated_target"] = {"target": tgt.goal.name, **why}
                return True
            ep.run("LEMMA", target=tgt, log=lambda p, fb, n: self._record(t, p, fb, n)).detail["router"] = why
            return True
        if s.decomposition:
            ep.run("ASSEMBLE")
            return True
        go, why = self.decide(self.top, self.top["tokens"], lam)
        if go or self.breakdowns >= self.cfg["max_breakdowns"]:
            rec = ep.run(RETRY)
            if rec.calls and not s.solved:
                self._record(self.top, s.candidate.parts, s.candidate.feedback, rec.tokens_out)
        else:
            self.breakdowns += 1
            rec = ep.run("SKETCH")
        rec.detail["router"] = {**why, "breakdowns": self.breakdowns}
        return True


# target-level actions used by B3 (registered here so that Episode.run logs them like any other action)
def _sketch(self: Episode, detail: dict) -> str:
    return self.make_sketch(detail) or "breakdown_ready"


def _lemma(self: Episode, detail: dict, target: D.Target, log) -> str:
    parts, fb, n = self.attempt_lemma(target)
    log(parts, fb, n)
    detail["target"], detail["proven"] = target.goal.name, fb.ok
    detail["category"] = fb.category
    return "lemma_proven" if fb.ok else f"lemma_failed:{fb.reason}"


Episode._sketch, Episode._lemma = _sketch, _lemma
Episode._assemble = lambda self, detail: self.assemble()

POLICIES = {p.name: p for p in (IndependentSampling, FixedRetryRepair, BinaryRouter, MultiActionRouter, RandomActions)}


def run_episode(ep: Episode, policy: Policy, max_actions: int = 64, should_stop=None) -> dict:
    """Shared loop: the same first attempt for every system, then the policy until solved, out of budget or finished."""
    s = ep.s
    ep.run(RETRY)
    stop = None
    idle = 0
    while not s.solved:
        if not ep.can_call() and not (s.decomposition and not s.decomposition.open_targets):
            stop = "budget"
            break
        if len(s.history) >= max_actions:
            stop = "max_actions"
            break
        if should_stop and should_stop():
            raise InterruptedError("stopped by the scheduler")
        before = len(s.history), s.budget.used
        if not policy.step(ep):
            stop = "no_eligible_action"
            break
        idle = idle + 1 if s.budget.used == before[1] else 0
        if idle >= 6:
            stop = "no_progress"
            break
    return {"solved": s.solved, "stop": "solved" if s.solved else stop, "tokens_out": s.budget.used,
            "tokens_in": sum(r.tokens_in for r in s.history), "n_calls": sum(r.calls for r in s.history)}


__all__ = ["POLICIES", "Policy", "run_episode", "eligible_actions", "OutOfBudget"]
