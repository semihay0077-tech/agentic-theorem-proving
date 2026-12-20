"""The four actions. Every model call goes through `Episode.call`, which enforces the budget."""
from __future__ import annotations

import hashlib
import re
import time
from collections import Counter

from ..lean.verify import Feedback, Goal, Parts
from ..model.interfaces import GenerationRequest, SamplingConfig
from ..retrieval.bm25 import tokenize
from . import decompose as D
from .prompts import proof_prompt, repair_prompt, sketch_prompt
from .state import REPAIR, REPLAN, RETRIEVE, RETRY, ActionRecord, Budget, Candidate, State

_CATEGORY_NAME = {"E1": "syntax error", "E2": "unknown identifier", "E3": "type mismatch", "E4": "missing instance",
                  "E5": "unsolved goals", "E6": "tactic failure", "E7": "timeout", "E8": "no complete code",
                  "E9": "rejected by safety checks", "E10": "other error"}


class OutOfBudget(Exception):
    """Not enough tokens left for another call."""


class Retriever:
    """BM25 over the Stage 2 index; returns declarations with types."""

    def __init__(self, index, decls: dict[str, dict]):
        self.index, self.decls = index, decls

    def search(self, query: str, k: int, exclude: set[str]) -> list[dict]:
        hits = self.index.search(tokenize(query), k, exclude)
        return [{"name": n, "score": s, **self.decls.get(n, {"kind": "theorem", "type": ""})} for n, s in hits]


def call_seed(problem: str, run_seed: int, kind: str, ordinal: int, prompt_hash: str) -> int:
    """Common random numbers: the same prompt at the same position gets the same seed in every system."""
    h = hashlib.sha256(f"{problem}|{run_seed}|{kind}|{ordinal}|{prompt_hash}".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


class Episode:
    """One (problem, seed, budget) run: state plus the action implementations shared by all systems."""

    def __init__(self, goal: Goal, seed: int, budget: int, cfg: dict, generator, verifier, retriever=None):
        self.cfg, self.gen, self.ver, self.ret = cfg, generator, verifier, retriever
        self.s = State(goal, Budget(budget), seed)
        self.sampling = SamplingConfig(**cfg["sampling"])
        self._ordinals: Counter = Counter()
        self._hits: tuple | None = None
        self._calls: list = []
        self._lean = 0.0
        self._retr = 0.0

    # ------------------------------------------------------------------ model calls
    def can_call(self) -> bool:
        return self.s.budget.remaining >= self.cfg["min_call_tokens"]

    def call(self, kind: str, messages: tuple, cap: str):
        """Generate with max_new = min(cap, remaining budget, context room). Charges the tokens returned."""
        if not self.can_call():
            raise OutOfBudget
        n_in = self.gen.count_tokens(messages)
        room = self.cfg["max_context"] - n_in - 8
        grant = min(self.cfg["caps"][cap], self.s.budget.remaining, room)
        if grant < min(self.cfg["min_call_tokens"], self.cfg["caps"][cap]):
            raise OutOfBudget
        req0 = GenerationRequest("", messages, grant, 0, self.sampling)
        key = (kind, req0.prompt_hash())
        seed = call_seed(self.s.goal.name, self.s.seed, kind, self._ordinals[key], key[1])
        self._ordinals[key] += 1
        rid = f"{self.s.goal.name}:{self.s.seed}:{kind}:{len(self._calls)}"
        res = self.gen.generate([GenerationRequest(rid, messages, grant, seed, self.sampling)])[0]
        if res.finish_reason == "error":
            raise RuntimeError(f"generation failed: {res.meta}")
        self.s.budget.charge(res.generated_tokens, grant)
        self._calls.append((kind, res, grant))
        return res

    def _fit_repair(self, fb: Feedback, lemmas=None) -> tuple:
        for level in range(3):
            p = repair_prompt(self.s.goal, fb, lemmas, level)
            if self.gen.count_tokens(p) <= self.cfg["max_prompt"]:
                return p
        return proof_prompt(self.s.goal, lemmas)      # the old code alone does not fit: start again

    # ------------------------------------------------------------------ bookkeeping
    def _check(self, goal: Goal, text: str, final: bool) -> tuple[Parts | None, Feedback]:
        parts, fb = self.ver.check_output(goal, text, final)
        self._lean += fb.t1_seconds + fb.t2_seconds
        return parts, fb

    def _accept(self, parts: Parts) -> None:
        from ..lean.verify import t2_code
        self.s.solved, self.s.final_code = True, t2_code(self.s.goal, parts.aux, parts.body)

    def _new_candidate(self, parts, fb: Feedback, origin: str, depth: int) -> Candidate:
        c = Candidate(parts, fb, origin, depth)
        self.s.candidate = c
        if fb.ok:
            self._accept(parts)
        else:
            self.s.failed.append(c)
        return c

    def run(self, action: str, **kw) -> ActionRecord:
        """Execute one action and append its record. Running out of budget inside an action is a normal failure."""
        s, before = self.s, self.s.candidate
        cat = s.category
        n0, self._lean, self._retr = len(self._calls), 0.0, 0.0
        detail: dict = {}
        try:
            reason = getattr(self, "_" + action.lower())(detail, **kw)
        except OutOfBudget:
            reason = "out_of_budget"
        calls = self._calls[n0:]
        new = s.candidate if s.candidate is not before else None
        improved = same = None
        if new and before and not new.feedback.ok and before.has_code and new.has_code:
            a, b = before.feedback, new.feedback
            improved = b.rho > a.rho or (0 < b.n_errors < a.n_errors)
            same = bool(a.errors) and before.error_hash() == new.error_hash()
        rec = ActionRecord(
            len(s.history), action, cat, sum(r.generated_tokens for _, r, _ in calls),
            sum(r.input_tokens for _, r, _ in calls), len(calls), s.solved, s.category, reason, improved, same,
            round(sum(r.gpu_seconds for _, r, _ in calls), 2), round(self._lean, 2), round(self._retr, 3),
            sum(bool(r.meta.get("cached")) for _, r, _ in calls), sum(r.finish_reason == "length" for _, r, _ in calls),
            {**detail, "calls": [{"kind": k, "key": r.meta.get("key"), "out": r.generated_tokens, "in": r.input_tokens,
                                  "grant": g, "finish": r.finish_reason} for k, r, g in calls],
             "progress": s.progress(), "remaining": s.budget.remaining})
        s.history.append(rec)
        return rec

    # ------------------------------------------------------------------ actions
    def _retry(self, detail: dict) -> str:
        """Fresh, independent whole-proof generation."""
        r = self.call("RETRY", proof_prompt(self.s.goal), "RETRY")
        parts, fb = self._check(self.s.goal, r.text, True)
        self._new_candidate(parts, fb, RETRY, 0)
        return fb.reason

    def _repair(self, detail: dict) -> str:
        """Targeted correction of the current candidate from Lean errors and open goals."""
        c = self.s.candidate
        r = self.call("REPAIR", self._fit_repair(c.feedback), "REPAIR")
        return self._finish_repair(c, r, REPAIR)

    def _finish_repair(self, c: Candidate, r, origin: str) -> str:
        parts, fb = self._check(self.s.goal, r.text, True)
        if parts and not fb.ok and "".join(parts.body.split()) == "".join(c.parts.body.split()):
            c.depth += 1
            return "no_change"
        self._new_candidate(parts, fb, origin, c.depth + 1)
        return fb.reason

    def query(self) -> str:
        """Statement identifiers, unknown identifiers and the constants of the open goals."""
        s = self.s
        q = [re.sub(r"^\s*theorem\s+\S+", "", s.goal.core)]
        if s.candidate:
            for e in s.candidate.feedback.errors[:4]:
                q += re.findall(r"unknown (?:identifier|constant) '([^']+)'", e["data"]) * 3
            q += [g.split("⊢")[-1] for g in s.candidate.feedback.goals[:2]]
        return " ".join(q)[:4000]

    def new_lemmas(self) -> list[dict]:
        """Top-k declarations not shown before; also used for eligibility, so the last result is kept."""
        key = (self.query(), len(self.s.shown_lemmas))
        if self._hits is None or self._hits[0] != key:
            self._hits = (key, self.ret.search(key[0], self.cfg["retrieval_k"], self.s.shown_lemmas))
        return self._hits[1]

    def _retrieve(self, detail: dict) -> str:
        """BM25 Top-5 new declarations, then repair (localised error) or a new proof with these lemmas in the prompt."""
        s, c, t0 = self.s, self.s.candidate, time.monotonic()
        hits = self.new_lemmas()
        self._retr = time.monotonic() - t0
        s.shown_lemmas |= {h["name"] for h in hits}
        detail["retrieved"] = [h["name"] for h in hits]
        if not hits:
            return "nothing_retrieved"
        repair = bool(c and c.has_code and c.feedback.category in ("E2", "E4", "E6") and c.feedback.rho >= 0.5
                      and self.cfg.get("retrieve_may_repair", True))
        detail["mode"] = "repair" if repair else "proof"
        if repair:
            r = self.call("RETRIEVE", self._fit_repair(c.feedback, hits), "RETRIEVE")
            out = self._finish_repair(c, r, RETRIEVE)
        else:
            r = self.call("RETRIEVE", proof_prompt(s.goal, hits), "RETRIEVE")
            parts, fb = self._check(s.goal, r.text, True)
            self._new_candidate(parts, fb, RETRIEVE, 0)
            out = fb.reason
        code = s.candidate.text if s.candidate else ""
        detail["used"] = [h["name"] for h in hits if re.search(r"(?<![\w.'])" + re.escape(h["name"]) + r"(?![\w'])", code)]
        return out

    # ---- decomposition primitives, shared by M1's REPLAN and B3
    def failure_summary(self) -> str:
        n = Counter(c.feedback.category for c in self.s.failed[-6:] if c.feedback.category)
        return ", ".join(f"{_CATEGORY_NAME.get(k, k)} x{v}" for k, v in n.most_common(3))

    def make_sketch(self, detail: dict) -> str | None:
        """One sketch call. Returns None if the decomposition is ready, else the failure reason."""
        s = self.s
        s.decomposition = None
        r = self.call("SKETCH", sketch_prompt(s.goal, self.failure_summary()), "SKETCH")
        parts, fb = self._check(s.goal, r.text, True)              # the model may have proved the theorem outright
        if fb.ok:
            self._new_candidate(parts, fb, REPLAN, 0)
            detail["sketch"] = "complete_proof"
            return "verified"
        t0 = time.monotonic()
        try:
            s.decomposition = D.build(s.goal, r.text, self.ver, str(self._ordinals["uid"] + 1),
                                      self.cfg.get("closing_claim", False))
            self._ordinals["uid"] += 1
            detail["sketch"], detail["lemmas"] = "valid", [t.goal.core for t in s.decomposition.targets]
            return None
        except D.SketchError as exc:
            detail["sketch"] = str(exc)
            return f"invalid_sketch:{exc}"
        finally:
            self._lean += time.monotonic() - t0

    def attempt_lemma(self, target: D.Target) -> tuple[Parts | None, Feedback, int]:
        r = self.call("LEMMA", proof_prompt(target.goal), "LEMMA")
        parts, fb = self._check(target.goal, r.text, False)
        target.attempts += 1
        if fb.ok:
            target.status, target.parts = "proven", parts
        return parts, fb, r.generated_tokens

    def assemble(self) -> str:
        """Final verification of the original theorem with all lemma proofs in one file."""
        parts = self.s.decomposition.assembled()
        fb = self.ver.check_parts(self.s.goal, parts, True)
        self._lean += fb.t1_seconds + fb.t2_seconds
        self.s.decomposition = None
        self._new_candidate(parts, fb, REPLAN, 0)
        return "verified" if fb.ok else f"assembly_failed:{fb.reason}"

    def _replan(self, detail: dict) -> str:
        """Decompose (or resume an unfinished decomposition), prove the lemmas, assemble, verify."""
        s = self.s
        if s.decomposition and s.decomposition.rounds >= self.cfg["replan_rounds"]:
            s.decomposition = None
        detail["resumed"] = s.decomposition is not None
        if s.decomposition is None:
            why = self.make_sketch(detail)
            if why:
                return why
        dec = s.decomposition
        dec.rounds += 1
        for t in dec.open_targets:
            for _ in range(self.cfg["lemma_attempts"]):
                self.attempt_lemma(t)
                if t.status == "proven":
                    break
            detail["proven"] = [x.goal.name for x in dec.targets if x.status == "proven"]
            if t.status != "proven":
                return "lemma_unproven"
        return self.assemble()
