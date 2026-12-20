"""Classification of Lean REPL responses.

Two distinct notions are kept strictly apart:
  * statement compatibility  — a theorem statement followed by a `sorry` placeholder elaborates without errors.
    This is NEVER a proof. The audit status is ELABORATES_WITH_PLACEHOLDER.
  * proof verification       — implemented in Stage 3/4 (requires no sorry, axiom whitelist, canonical statement).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

SORRY_WARNING = "declaration uses 'sorry'"


class AuditStatus(str, Enum):
    ELABORATES_WITH_PLACEHOLDER = "ELABORATES_WITH_PLACEHOLDER"   # statement OK; placeholder present; NOT proved
    STATEMENT_ERROR = "STATEMENT_ERROR"
    NO_PLACEHOLDER_WARNING = "NO_PLACEHOLDER_WARNING"             # unexpected: sorry not reported -> investigate
    TIMEOUT = "TIMEOUT"
    REPL_FAILURE = "REPL_FAILURE"


@dataclass
class LeanMessage:
    severity: str
    data: str
    pos: dict | None = None
    end_pos: dict | None = None

    @classmethod
    def from_json(cls, m: dict) -> "LeanMessage":
        return cls(severity=m.get("severity", ""), data=m.get("data", ""), pos=m.get("pos"), end_pos=m.get("endPos"))


@dataclass
class LeanResponse:
    env: int | None = None
    messages: list[LeanMessage] = field(default_factory=list)
    sorries: list[dict] = field(default_factory=list)
    raw: dict | None = None
    timeout: bool = False
    failure: str | None = None

    @classmethod
    def from_json(cls, obj: dict) -> "LeanResponse":
        if "message" in obj and "messages" not in obj and "env" not in obj:
            # REPL-level error such as an unknown environment id
            return cls(raw=obj, failure=str(obj.get("message")))
        return cls(env=obj.get("env"), messages=[LeanMessage.from_json(m) for m in obj.get("messages", [])],
                   sorries=list(obj.get("sorries", [])), raw=obj)

    @property
    def errors(self) -> list[LeanMessage]:
        return [m for m in self.messages if m.severity == "error"]

    @property
    def has_sorry_warning(self) -> bool:
        return any(m.severity == "warning" and SORRY_WARNING in m.data for m in self.messages)


def classify_statement_audit(resp: LeanResponse) -> AuditStatus:
    if resp.timeout:
        return AuditStatus.TIMEOUT
    if resp.failure is not None:
        return AuditStatus.REPL_FAILURE
    if resp.errors:
        return AuditStatus.STATEMENT_ERROR
    if not resp.has_sorry_warning:
        return AuditStatus.NO_PLACEHOLDER_WARNING
    return AuditStatus.ELABORATES_WITH_PLACEHOLDER


# ---------------------------------------------------------------- error taxonomy (Stage 1, report 06 §4)
_TAXONOMY = [
    ("E1", "SYNTAX", re.compile(r"unexpected token|expected '|expected term|unknown command|unterminated")),
    ("E2", "UNKNOWN_IDENT", re.compile(r"unknown identifier|unknown constant|unknown namespace|invalid field")),
    ("E3", "TYPE_MISMATCH", re.compile(r"type mismatch|application type mismatch|function expected")),
    ("E4", "INSTANCE", re.compile(r"failed to synthesize")),
    ("E7", "TIMEOUT", re.compile(r"deterministic timeout|maximum recursion depth|heartbeats")),
    ("E6", "TACTIC_FAIL", re.compile(r"linarith failed|nlinarith|omega|simp made no progress|ring failed|"
                                     r"norm_num failed|decide failed|positivity failed|failed to prove")),
    ("E5", "UNSOLVED_GOALS", re.compile(r"unsolved goals")),
]


def categorize_error(text: str) -> tuple[str, str]:
    for code, name, rx in _TAXONOMY:
        if rx.search(text):
            return code, name
    return "E10", "OTHER"


def first_error_category(resp: LeanResponse) -> tuple[str, str] | None:
    errs = resp.errors
    if not errs:
        return None
    errs = sorted(errs, key=lambda m: ((m.pos or {}).get("line", 0), (m.pos or {}).get("column", 0)))
    return categorize_error(errs[0].data)


TRY_THIS = re.compile(r"Try this:\s*(.+)", re.S)


def parse_exact_probe(resp: LeanResponse) -> str | None:
    """Return the suggested term if `exact?` closed the goal, else None."""
    if resp.errors:
        return None
    for m in resp.messages:
        mm = TRY_THIS.search(m.data)
        if mm:
            return mm.group(1).strip()
    return None
