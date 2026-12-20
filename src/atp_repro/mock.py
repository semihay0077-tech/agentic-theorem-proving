"""SIMULATED stand-ins for Lean and the language model, for the CPU-only demonstration (Mode A).

This is a copy of the rule-based fakes of the research test suite (`tests/fakes.py`), made importable without the test
package. Nothing produced with these classes is evidence about real Lean, the real prover or the benchmarks:
  * FakePool        "Lean": `bad_*` tokens are errors (`bad_name` -> unknown identifier, i.e. category E2),
                    `sorry` is a gap, `slow_tactic` a timeout; `#print axioms` reports the standard axioms.
  * FakeModel       "model": the text is chosen by a Python rule; one token per character.
The real controller, actions, prompts, eligibility rules and budget accounting of `atp.agent` are used unchanged.
"""
import re
import tempfile
import threading
import time

HEADER = "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n"

from atp.agent.actions import Episode, Retriever
from atp.experiment.runner import load_agent_config
from atp.experiment.store import CachedGenerator
from atp.lean.messages import LeanMessage, LeanResponse
from atp.lean.verify import Goal, Verifier
from atp.model.interfaces import GenerationResult
from atp.retrieval.bm25 import BM25Index, tokenize

G = Goal("demo_thm", HEADER, "theorem demo_thm (x : ℝ) (h₀ : x = 1) :\n    x + 1 = 2 := by\n")
OK = "```lean4\n" + HEADER + "theorem demo_thm (x : ℝ) (h₀ : x = 1) : x + 1 = 2 := by\n  good_tactic\n```"
BAD = OK.replace("good_tactic", "bad_tactic")
SKETCH = OK.replace("  good_tactic", "  have h₁ : x = 1 := by sorry\n  have h₂ : x + 1 = 1 + 1 := by\n    bad_tactic\n  good_tactic")


class FakePool:
    """Rules: `bad_*` -> error, `sorry` -> gap, `extract_goal` -> a theorem, `slow_tactic` -> timeout."""
    size = 1

    def __init__(self):
        self.n = 0

    def check(self, code, timeout, header=None):
        self.n += 1
        if "slow_tactic" in code:
            return LeanResponse(timeout=True)
        msgs, sorries = [], []
        for i, line in enumerate(code.split("\n"), 1):
            for m in re.finditer(r"bad_\w+", line):
                text = "unknown identifier 'Foo.bar'" if m.group(0) == "bad_name" else \
                    "linarith failed to find a contradiction\nx : ℝ\n⊢ False"
                msgs.append(LeanMessage("error", text, {"line": i, "column": m.start()}, {"line": i, "column": m.end()}))
            for m in re.finditer(r"extract_goal \* using (\w+); sorry", line):
                msgs.append(LeanMessage("info", f"theorem {m.group(1)} (x : ℝ) (h₀ : x = 1) : claim_{m.group(1)[-1]} := sorry"))
            for m in re.finditer(r"(?<![\w.])sorry(?![\w'])", line):
                claim = re.search(r"have \S+ : (.*?) :=", line)
                sorries.append({"pos": {"line": i, "column": m.start()},
                                "goal": f"x : ℝ\n⊢ {claim.group(1) if claim else 'x + 1 = 2'}"})
        if sorries:
            msgs.append(LeanMessage("warning", "declaration uses 'sorry'"))
        for m in re.finditer(r"#print axioms (\S+)", code):
            extra = "Lean.ofReduceBool, " if "sneaky_axiom" in code else ""
            msgs.append(LeanMessage("info", f"'{m.group(1)}' depends on axioms: [{extra}propext,\n Classical.choice, Quot.sound]"))
        return LeanResponse(env=1, messages=msgs, sorries=sorries)

    def close(self):
        pass


def fake_compile(text, _dir, _timeout):
    r = FakePool().check(text, 1)
    msgs = [m for m in r.messages if "declaration uses" not in m.data]
    for i, line in enumerate(text.split("\n"), 1):
        if re.search(r"^\s*sorry", line):
            msgs.append(LeanMessage("warning", "declaration uses 'sorry'", {"line": i, "column": 0}))
    same = "false" if "open Evil" in text else "true"
    msgs.append(LeanMessage("info", f"[atp-verify] theorem=true statement_match={same}"))
    return (1 if r.errors else 0), msgs, ""


def verifier():
    return Verifier(FakePool(), ".", compile_file=fake_compile)


class FakeModel:
    """Output decided by `rule(messages, seed)`; one token per character, cut at max_new_tokens."""
    name = "fake"

    def __init__(self, rule, delay=0.0):
        self.rule, self.calls, self.delay, self.lock = rule, [], delay, threading.Lock()
        self.fail_after = None

    def describe(self):
        return {"backend": "fake"}

    def healthy(self):
        return True

    def count_tokens(self, messages):
        return sum(len(c) for _, c in messages) // 4

    def generate(self, reqs):
        out = []
        for r in reqs:
            with self.lock:
                self.calls.append(r)
                if self.fail_after is not None and len(self.calls) > self.fail_after:
                    raise KeyboardInterrupt
            time.sleep(self.delay)
            t = self.rule(r.messages, r.seed)
            cut = t[:r.max_new_tokens]
            out.append(GenerationResult(r.request_id, cut, list(range(len(cut))), self.count_tokens(r.messages),
                                        "length" if len(t) > len(cut) else "stop", 0.1, "fake"))
        return out


def cfg(**kw):
    c = dict(load_agent_config()["common"], min_call_tokens=50,
             caps={"RETRY": 600, "REPAIR": 600, "RETRIEVE": 600, "SKETCH": 900, "LEMMA": 400})
    c.update(kw)
    return c


def retriever():
    words = "alpha beta gamma delta eps zeta eta real theta iota kappa".split()
    decls = {f"Real.lemma_{w}": {"kind": "theorem", "type": f"{w} x = 1"} for w in words}
    return Retriever(BM25Index.build((n, tokenize(n + " " + d["type"])) for n, d in decls.items()), decls)


def episode(rule, budget=20000, c=None):
    return Episode(G, 1, budget, c or cfg(), CachedGenerator(FakeModel(rule), tempfile.mkdtemp()), verifier(), retriever())


def kind(messages):
    t = messages[-1][1]
    if "proof skeleton" in t:
        return "SKETCH"
    if "is not correct" in t:
        return "REPAIR"
    if "atp_lemma_" in t:
        return "LEMMA"
    return "RETRIEVE" if "exist in Mathlib" in t else "RETRY"


def lemma_answer(messages, tactic="good_tactic"):
    stmt = re.search(r"(theorem atp_lemma_.*?) := by sorry", messages[0][1], re.S).group(1)
    return f"```lean4\n{stmt} := by\n  {tactic}\n```"
