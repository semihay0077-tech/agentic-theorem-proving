"""Logic of the real-Lean decomposition check, with a SIMULATED Lean. Says nothing about real Lean."""
import re
import unittest

from tests.fakes import FakePool, fake_compile
from tests.helpers import HEADER

from atp.experiment.integration import decomposition_check
from atp.lean.messages import LeanMessage, LeanResponse
from atp.lean.verify import Verifier

HYP = "(x : ℝ) (h₀ : 0 < x) (h₁ : x ^ 2 = 4)"


class Pool(FakePool):
    def __init__(self, ambiguous, leak=False, blind=False):
        super().__init__()
        self.ambiguous, self.leak, self.blind = ambiguous, leak, blind

    def check(self, code, timeout, header=None):
        r = super().check(re.sub(r"\(extract_goal.*?; sorry\)", "sorry", code), timeout, header)
        claims = []
        for s in r.sorries:
            line = code.split("\n")[s["pos"]["line"] - 1]
            m = re.search(r"have \S+ : (.*?) :=", line)
            s["goal"] = "⊢ " + (m.group(1) if m else "x = 2")
            e = re.search(r"extract_goal \* using (\w+);", line)
            if e:
                ctx = claims + (["x = 2"] if self.leak else [])
                r.messages.append(LeanMessage("info", f"theorem {e.group(1)} {HYP}" + "".join(
                    f" ({h} : {c})" for h, c in zip(("h₂", "h₃", "h₄"), ctx)) + f" : {s['goal'][2:]} := sorry"))
            claims.append(s["goal"][2:])
        wrong = "exact h₀" in code and not self.blind
        if wrong or (self.ambiguous and " mul_eq_zero.mp" in code):
            r.messages.append(LeanMessage("error", "ambiguous, possible interpretations" if not wrong else "type mismatch", {"line": 1, "column": 0}))
        return LeanResponse(env=1, messages=r.messages, sorries=r.sorries)


class TestDecompositionCheck(unittest.TestCase):
    def run_check(self, **kw):
        return decomposition_check(Verifier(Pool(**kw), ".", compile_file=fake_compile), HEADER)

    def test_both_lean_behaviours(self):
        for ambiguous, n in ((False, 2), (True, 3)):
            r = self.run_check(ambiguous=ambiguous)
            self.assertTrue(r["ok"], r["error"])
            self.assertEqual((len(r["plain"]["lemmas"]), len(r["names"]["lemmas"])), (2, n))
            self.assertEqual(len(r["names"]["spoiled"]), 2 * n)

    def test_defects_are_detected(self):
        self.assertIn("lemma hypotheses", self.run_check(ambiguous=True, leak=True)["error"])
        self.assertFalse(self.run_check(ambiguous=False, blind=True)["ok"])


if __name__ == "__main__":
    unittest.main()
