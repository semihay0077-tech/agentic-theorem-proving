"""Worked example of the M1 decision rule, computed by the frozen controller code with the frozen calibration.

    score(a) = gain(a) / (cost(a) + 1)        gain(a) = p(a | k) * m(a)        (manuscript Eq. 3 and Appendix A)

`explain_decision(...)` builds the state after a failed shared first attempt, asks the real `MultiActionRouter`
(`atp.agent.policies`) for its scores, and decomposes every number into its sources: the calibrated probability
(table entry or marginal), each multiplicative modifier, and the shrunk cost estimate. Lean and the model are the
SIMULATED stand-ins of `atp_repro.mock` (only the error message of the first attempt matters here); the calibration,
configuration, eligibility rules and scoring are the real, frozen ones.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from atp.agent import policies as P
from atp.agent.actions import Episode
from atp.config import deep_merge
from atp.experiment.runner import load_agent_config
from atp.experiment.store import CachedGenerator

from . import mock

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = ROOT / "results" / "summary" / "calibration_frozen.json"

# first-attempt answers of the simulated model that give a chosen Lean error category in the simulated Lean
FIRST_ATTEMPT = {
    "E2": mock.BAD.replace("bad_tactic", "good_x\n  bad_name"),        # unknown identifier
    "E6": mock.BAD,                                                       # tactic failure (linarith failed)
}


def frozen_calibration() -> dict:
    return json.loads(CALIBRATION.read_text(encoding="utf-8"))


def system_cfg(system: str = "M1") -> dict:
    """The configuration of one system exactly as the experiment runner builds it (common + system overrides)."""
    cfg = load_agent_config()
    s = cfg["systems"][system]
    return {**deep_merge(cfg["common"], s.get("set", {})), "policy": s["policy"]}


def state_after_first_attempt(category: str = "E2", system: str = "M1", budget: int = 32768) -> Episode:
    """An episode whose shared first attempt (RETRY) failed with the given category in the simulated Lean."""
    answer = FIRST_ATTEMPT[category]
    gen = CachedGenerator(mock.FakeModel(lambda messages, seed: answer), tempfile.mkdtemp(prefix="atp_demo_"))
    ep = Episode(mock.G, 101, budget, system_cfg(system), gen, mock.verifier(), mock.retriever())
    ep.run("RETRY")
    return ep


def explain_decision(category: str = "E2", system: str = "M1") -> dict:
    """Returns eligible actions, the router's own scores, a step-by-step decomposition and the chosen action."""
    cal, ep = frozen_calibration(), state_after_first_attempt(category, system)
    cfg = ep.cfg
    router = P.MultiActionRouter(cfg, cal)
    eligible = P.eligible_actions(ep, cfg)
    scores = router.scores(ep, eligible)
    s, k = ep.s, ep.s.category
    rows = {}
    for a in eligible:
        key = f"{a}|{k}"
        if cfg["use_error_features"] and key in cal["p_table"]:
            p, p_src = cal["p_table"][key], f"p_table[{key}]"
        else:
            p, p_src = cal["p_marginal"][a], f"p_marginal[{a}]"
        mods = []
        if cfg["use_history"]:
            f = s.consecutive_failures(a)
            mods.append((f"gamma^{f} (consecutive failures of {a})", cfg["gamma"] ** f))
        if cfg["use_error_features"] and a == P.RETRIEVE and k == "E2":
            mods.append(("boost_unknown (RETRIEVE on E2)", cfg["boost_unknown"]))
        obs = s.observed_tokens(a)
        n0, prior = cfg["cost_prior_n"], cal["mean_tokens"][a]
        cost = (n0 * prior + sum(obs)) / (n0 + len(obs))
        rows[a] = {"p": p, "p_source": p_src, "modifiers": mods, "gain": scores[a]["gain"],
                   "cost_formula": f"({n0} x {prior:.1f} + {sum(obs)}) / ({n0} + {len(obs)})", "cost": round(cost, 1),
                   "score": scores[a]["score"]}
    chosen = min(eligible, key=lambda x: (-scores[x]["score"], scores[x]["cost"], P.ORDER.index(x)))
    return {"system": system, "category": k, "first_attempt_tokens": s.history[0].tokens_out,
            "remaining_budget": s.budget.remaining,
            "eligible": eligible, "not_eligible": [a for a in cfg["actions"] if a not in eligible],
            "rows": rows, "router_scores": scores, "chosen": chosen}


def format_decision(d: dict) -> str:
    out = [f"System {d['system']}: shared first attempt failed with category {d['category']} "
           f"(it used {d['first_attempt_tokens']} simulated tokens).",
           f"Eligible actions: {', '.join(d['eligible'])}; not eligible: {', '.join(d['not_eligible']) or '-'}"]
    for a, r in d["rows"].items():
        mods = " x ".join(f"{v:g} [{n}]" for n, v in r["modifiers"]) or "1"
        out.append(f"  {a:<9} p = {r['p']:.5f} ({r['p_source']}); m = {mods}; gain = {r['gain']:.6f}")
        out.append(f"  {'':<9} cost = {r['cost_formula']} = {r['cost']:.1f};  score = gain/(cost+1) = {r['score']:.3e}")
    out.append(f"Chosen: {d['chosen']} (highest score; ties -> lower cost, then REPAIR, RETRIEVE, RETRY, REPLAN)")
    return "\n".join(out)


if __name__ == "__main__":
    for cat in ("E2", "E6"):
        print(format_decision(explain_decision(cat)))
        print()
