"""Prompts. The proof and correction prompts follow the official Goedel-Prover-V2 templates (DeepSeekCoTHandler in
Goedel-LM/Goedel-Prover-V2 src/utils.py, Apache-2.0); `error_text` re-implements its `get_error_str` format.
RETRIEVE and REPLAN add to the official prompt; they are used unchanged by every system that enables the action."""
from __future__ import annotations

from ..lean.verify import Feedback, Goal

_PLAN = ("Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining "
         "the main proof steps and strategies.\nThe plan should highlight key ideas, intermediate lemmas, and proof "
         "structures that will guide the construction of the final formal proof.")
_FIX = ("Before producing the Lean 4 code to formally prove the given theorem, provide a detailed analysis of the error "
        "message.")


def _task(goal: Goal) -> str:
    return f"Complete the following Lean 4 code:\n\n```lean4\n{goal.header}{goal.core.strip()} := by sorry```\n\n"


def lemma_block(lemmas: list[dict]) -> str:
    lines = "\n".join(f"-- {h['kind']} {h['name']} : {' '.join(h['type'].split())[:400]}" for h in lemmas)
    return ("The following declarations exist in Mathlib and may be useful. Use one only if it really applies, and "
            f"respect its exact name and type.\n\n```lean4\n{lines}\n```\n\n")


def proof_prompt(goal: Goal, lemmas: list[dict] | None = None) -> tuple:
    return (("user", _task(goal) + (lemma_block(lemmas) if lemmas else "") + _PLAN),)


def error_text(code: str, errors: list[dict], max_errors: int = 8, max_msg: int = 1500) -> str:
    """Official error format: up to 8 errors, each with 4 lines of context and <error></error> around the span."""
    lines, out = code.split("\n"), []
    for i, e in enumerate(errors[:max_errors], 1):
        pos = e.get("pos") or {}
        s = min(max(pos.get("line", 1) - 1, 0), len(lines) - 1)
        c = min(pos.get("column", 0), len(lines[s]))
        end = e.get("endPos")
        t = min(max(end["line"] - 1, s), len(lines) - 1) if end else s
        d = min(end["column"], len(lines[t])) if end else len(lines[s])
        seg = lines[max(0, s - 4):s]
        if s == t:
            seg.append(lines[s][:c] + "<error>" + lines[s][c:d] + "</error>" + lines[s][d:])
        else:
            seg.append(lines[s][:c] + "<error>" + lines[s][c:])
            mid = lines[s + 1:t]
            seg += mid[:5] + (["  ... --[Truncated]-- ..."] if len(mid) > 5 else [])
            seg.append(lines[t][:d] + "</error>" + lines[t][d:])
        if t + 1 < len(lines) and not lines[t + 1].startswith("#print"):
            seg.append(lines[t + 1])
        msg = e["data"] if len(e["data"]) <= max_msg else e["data"][:max_msg] + " ... [truncated]"
        out.append(f"\nError {i}:\n\nCorresponding Code:\n```lean4\n" + "\n".join(seg) + f"\n```\n\nError Message: {msg}\n")
    if len(errors) > max_errors:
        out.append(f"\n... [Omitted {len(errors) - max_errors} more errors] ...\n")
    return "".join(out)


def repair_prompt(goal: Goal, fb: Feedback, lemmas: list[dict] | None = None, level: int = 0) -> tuple:
    """Official correction dialogue; the previous turn holds the Lean code only (D-04). `level` shrinks the feedback."""
    n_err, n_msg, n_goals = [(8, 1500, 4), (4, 700, 2), (1, 400, 1)][level]
    code = fb.code.split("\n\n#print axioms")[0]
    if fb.timeout:
        err = "\nError 1:\n\nError Message: (timeout) Lean did not finish checking this proof. Avoid expensive tactic calls.\n"
        goals = []
    else:
        err = error_text(fb.code, fb.errors, n_err, n_msg)
        goals = [g for g in fb.goals if g not in err][:n_goals]
    text = ("The proof (Round 0) is not correct. Following is the compilation error message, where we use <error></error> "
            f"to signal the position of the error.\n\n{err}")
    if goals:
        text += "\nGoals that remain open at the errors:\n```lean4\n" + "\n\n".join(g[:1200] for g in goals) + "\n```\n"
    text += "\n" + (lemma_block(lemmas) if lemmas else "") + "\n" + _FIX
    return (("user", _task(goal) + _PLAN), ("assistant", f"```lean4\n{goal.header}{code}\n```"), ("user", text))


def sketch_prompt(goal: Goal, failures: str = "") -> tuple:
    text = _task(goal)
    if failures:
        text += f"Earlier direct attempts failed ({failures}). Use a different decomposition of the problem.\n\n"
    text += (
        "Do not write a complete proof now. Produce a proof skeleton that reduces the theorem to simpler intermediate "
        "lemmas.\nFirst explain the mathematical argument and name the intermediate claims. Then write the Lean 4 code "
        "with these rules:\n"
        "1. Keep the theorem statement unchanged.\n"
        "2. State between 2 and 5 intermediate claims inside the proof, each exactly in the form "
        "`have h₁ : <precise statement> := by sorry`. Every claim must be true, strictly simpler than the theorem, and "
        "not a restatement of it.\n"
        "3. After the claims, derive the goal from them with complete tactic steps that contain no `sorry`.\n"
        "4. Put the final skeleton in one ```lean4 code block.")
    return (("user", text),)
