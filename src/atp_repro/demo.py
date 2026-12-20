"""Mode A: CPU-only demonstration of the agent loop (no GPU, no model download, no Lean, no Mathlib).

    python -m atp_repro.demo                 # or: python scripts/demo.py

Every system (B1, B2, B3, M1 and the four M1 ablations) runs ONE SIMULATED episode through the real episode loop
(`atp.agent.policies.run_episode`), the real actions, prompts, eligibility rules, token budget and frozen calibration.
Lean and the language model are replaced by the rule-based stand-ins of `atp_repro.mock`:

  * every fresh proof (RETRY) and every plain repair still contains an unknown identifier (Lean category E2);
  * an answer to a RETRIEVE prompt uses a retrieved library lemma and is accepted by the simulated Lean.

The output therefore shows HOW the systems decide, not how well they prove. ALL NUMBERS PRINTED HERE ARE SIMULATED.
The experimental results are in results/ and are reproduced by `python scripts/analyze_results.py`.
"""
from __future__ import annotations

import tempfile

from atp.agent import policies as P
from atp.agent.actions import Episode
from atp.experiment.store import CachedGenerator

from . import mock
from .controller_example import frozen_calibration, system_cfg

SYSTEMS = ["B1", "B2", "B3", "M1", "M1_no_cost", "M1_no_repair", "M1_no_retrieve", "M1_no_error_features"]
FAIL = mock.BAD.replace("bad_tactic", "good_x\n  bad_name")                       # unknown identifier (E2)
SOLVE = mock.OK.replace("good_tactic", "good_tactic [Real.lemma_real]")


def simulated_model(messages, seed):
    """The simulated prover: only an answer to a RETRIEVE prompt (library lemmas shown) is correct."""
    return SOLVE if "exist in Mathlib" in messages[-1][1] else FAIL       # the RETRIEVE prompt lists library lemmas


def run_system(system: str, budget: int = 32768) -> dict:
    cfg, cal = system_cfg(system), frozen_calibration()
    gen = CachedGenerator(mock.FakeModel(simulated_model), tempfile.mkdtemp(prefix="atp_demo_"))
    ep = Episode(mock.G, 101, budget, cfg, gen, mock.verifier(), mock.retriever())
    res = P.run_episode(ep, P.POLICIES[cfg["policy"]](cfg, cal), max_actions=cfg["max_actions"])
    steps = []
    for r in ep.s.history:
        router = (r.detail or {}).get("router")
        steps.append({"action": r.action, "category_after": r.category_after, "success": r.success,
                      "tokens": r.tokens_out, "router": router})
    return {"system": system, **res, "steps": steps}


def main() -> None:
    print("SIMULATED DEMONSTRATION - mock Lean and mock model; numbers are not experimental results.\n")
    for system in SYSTEMS:
        r = run_system(system)
        shown = r["steps"][:10]
        path = " -> ".join(f"{s['action']}({'ok' if s['success'] else s['category_after']})" for s in shown)
        path += f" -> ... ({len(r['steps']) - 10} more actions)" if len(r["steps"]) > 10 else ""
        print(f"{system:<21} solved={str(r['solved']):<5} stop={r['stop']:<18} simulated tokens={r['tokens_out']:>6}")
        print(f"{'':<21} {path}")
        if system == "M1":
            for i, s in enumerate(r["steps"][1:8], 2):
                if s["router"]:
                    ranked = sorted(s["router"].items(), key=lambda kv: -kv[1]["score"])
                    print(f"{'':<23}step {i}: " + ", ".join(f"{a} {v['score']:.2e}" for a, v in ranked))
    print("\nB1 resamples and never sees the error; B2 repairs on a fixed schedule; B3 keeps attempting (its frozen "
          "lambda makes breakdowns rare); M1 repairs first (highest calibrated success per token, damped after each same-error repair) "
          "until the repair depth limit of 3, then moves to RETRIEVE, which solves the simulated problem. M1_no_retrieve cannot solve it.")


if __name__ == "__main__":
    main()
