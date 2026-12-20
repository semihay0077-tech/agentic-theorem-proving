"""Statement-compatibility audit: does each benchmark statement elaborate (with a placeholder) in a given
Lean environment? Resumable via a checksummed JSONL checkpoint (last record per key wins).

IMPORTANT: ELABORATES_WITH_PLACEHOLDER means only that the *statement* type-checks. It is not a proof.

Transient outcomes (TIMEOUT, REPL_FAILURE) are retried up to `max_attempts` times with a doubled timeout.
If they persist they are NOT treated as statement incompatibility: they become review items.
NO_PLACEHOLDER_WARNING is also a review item. Only STATEMENT_ERROR is an automatic (pre-registered) exclusion.
A record is reused only if its statement fingerprint equals the current statement's.
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Callable, Iterable, Protocol

from ..eventlog import JsonlCheckpoint
from ..lean.messages import AuditStatus, LeanResponse, classify_statement_audit
from .loaders import Problem

TRANSIENT = {AuditStatus.TIMEOUT.value, AuditStatus.REPL_FAILURE.value}
REVIEW_ONLY = {AuditStatus.NO_PLACEHOLDER_WARNING.value}


class Checker(Protocol):
    def check(self, code: str, timeout: float) -> LeanResponse: ...


def audit_key(env_id: str, p: Problem) -> str:
    return f"{env_id}::{p.problem_id}"


def audit_statements(problems: Iterable[Problem], checker: Checker, checkpoint: JsonlCheckpoint, env_id: str,
                     timeout: float = 120.0, max_attempts: int = 3,
                     progress: Callable[[int, int], None] | None = None) -> dict[str, dict]:
    problems = list(problems)
    existing = checkpoint.records()
    for i, p in enumerate(problems, 1):
        key = audit_key(env_id, p)
        prev = existing.get(key)
        attempt = 1
        if prev is not None and prev.get("statement_sha256") == p.statement_sha256:
            if prev["status"] not in TRANSIENT or prev.get("attempt", 1) >= max_attempts:
                continue
            attempt = prev.get("attempt", 1) + 1
        t = timeout * (2 ** (attempt - 1))
        t0 = time.monotonic()
        resp = checker.check(p.audit_code(), timeout=t)
        status = classify_statement_audit(resp)
        checkpoint.add(key, env_id=env_id, problem_id=p.problem_id, dataset=p.dataset, name=p.name,
                       source_key=p.source_key, source_split=p.source_split,
                       statement_sha256=p.statement_sha256, status=status.value, attempt=attempt,
                       timeout_s=t, seconds=round(time.monotonic() - t0, 3),
                       errors=[{"pos": m.pos, "data": m.data[:2000]} for m in resp.errors][:10],
                       warnings=[m.data[:500] for m in resp.messages if m.severity == "warning"][:10],
                       failure=resp.failure, timeout=resp.timeout)
        if progress:
            progress(i, len(problems))
    return current_records(checkpoint, env_id, problems)


def current_records(checkpoint: JsonlCheckpoint, env_id: str, problems: list[Problem]) -> dict[str, dict]:
    """Latest record per problem whose statement fingerprint matches the current statement."""
    recs = checkpoint.records()
    out = {}
    for p in problems:
        r = recs.get(audit_key(env_id, p))
        if r is not None and r.get("statement_sha256") == p.statement_sha256:
            out[audit_key(env_id, p)] = r
    return out


def summarize_audit(records: dict[str, dict]) -> dict:
    by = Counter((r["dataset"], r["source_split"], r["status"]) for r in records.values())
    out: dict = {}
    for (ds, split, st), n in sorted(by.items()):
        out.setdefault(ds, {}).setdefault(split, {})[st] = n
    return out


def eligible_ids(records: dict[str, dict]) -> set[str]:
    return {r["problem_id"] for r in records.values() if r["status"] == AuditStatus.ELABORATES_WITH_PLACEHOLDER.value}


def rule_exclusions(records: dict[str, dict]) -> dict[str, str]:
    """Pre-registered automatic exclusions: statements that deterministically fail to elaborate."""
    return {r["problem_id"]: "statement_does_not_elaborate" for r in records.values()
            if r["status"] == AuditStatus.STATEMENT_ERROR.value}


def review_items(records: dict[str, dict]) -> list[dict]:
    """Outcomes that must not become automatic exclusions."""
    items = []
    for r in records.values():
        if r["status"] in TRANSIENT or r["status"] in REVIEW_ONLY:
            items.append({"problem_id": r["problem_id"], "status": r["status"], "attempt": r.get("attempt", 1),
                          "failure": r.get("failure"), "errors": r.get("errors", [])[:2]})
    return items
