"""Episode state, strict token budget and action history."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from ..lean.verify import Feedback, Goal, Parts
from .decompose import Decomposition

RETRY, REPAIR, RETRIEVE, REPLAN = ACTIONS = ("RETRY", "REPAIR", "RETRIEVE", "REPLAN")


class BudgetExceeded(RuntimeError):
    """A generation returned more tokens than granted: a harness bug that must never be ignored."""


@dataclass
class Budget:
    total: int
    used: int = 0

    @property
    def remaining(self) -> int:
        return self.total - self.used

    def charge(self, n: int, granted: int) -> None:
        if n < 0 or n > granted or self.used + n > self.total:
            raise BudgetExceeded(f"{n} tokens for a grant of {granted} (used {self.used}/{self.total})")
        self.used += n


@dataclass
class Candidate:
    parts: Parts | None
    feedback: Feedback
    origin: str
    depth: int = 0                        # consecutive repairs in this lineage

    @property
    def has_code(self) -> bool:
        return self.parts is not None

    @property
    def text(self) -> str:
        return f"{self.parts.aux}\n:= by\n{self.parts.body}" if self.parts else ""

    def error_hash(self) -> str:
        return hashlib.sha256("\x00".join(e["data"] for e in self.feedback.errors).encode()).hexdigest()[:12]


@dataclass
class ActionRecord:
    t: int
    action: str
    category_before: str | None
    tokens_out: int
    tokens_in: int
    calls: int
    success: bool
    category_after: str | None
    reason: str
    improved: bool | None = None
    same_error: bool | None = None
    model_seconds: float = 0.0
    lean_seconds: float = 0.0
    retrieval_seconds: float = 0.0
    cached_calls: int = 0
    truncated_calls: int = 0
    detail: dict = field(default_factory=dict)


@dataclass
class State:
    goal: Goal
    budget: Budget
    seed: int
    candidate: Candidate | None = None
    failed: list[Candidate] = field(default_factory=list)
    history: list[ActionRecord] = field(default_factory=list)
    decomposition: Decomposition | None = None
    shown_lemmas: set = field(default_factory=set)
    solved: bool = False
    final_code: str | None = None

    @property
    def category(self) -> str | None:
        return self.candidate.feedback.category if self.candidate else None

    def count(self, action: str) -> int:
        return sum(r.action == action for r in self.history)

    def consecutive_failures(self, action: str) -> int:
        n = 0
        for r in reversed([r for r in self.history if r.action == action]):
            if r.success:
                break
            n += 1
        return n

    def observed_tokens(self, action: str) -> list[int]:
        return [r.tokens_out for r in self.history if r.action == action]

    def last(self, action: str) -> ActionRecord | None:
        return next((r for r in reversed(self.history) if r.action == action), None)

    def error_diversity(self) -> float:
        errs = [e["data"].strip() for c in self.failed for e in c.feedback.errors]
        return len(set(errs)) / len(errs) if errs else 1.0

    def progress(self) -> dict:
        fb = self.candidate.feedback if self.candidate else None
        return {"n_errors": fb.n_errors if fb else None, "rho": fb.rho if fb else 0.0,
                "open_goals": len(fb.goals) if fb else None,
                "lemmas_proven": self.decomposition.proven_fraction if self.decomposition else None,
                "failed_candidates": len(self.failed), "error_diversity": round(self.error_diversity(), 4)}
