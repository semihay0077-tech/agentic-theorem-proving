"""Exact and near-duplicate detection for theorem statements.

Normalisation (for comparison only; stored statements are never modified):
  1. drop the `theorem <name>` prefix and the trailing `:= by` / `:=\nby`,
  2. rename binder names introduced as `(a b : T)` / `{a : T}` / `[inst : T]` to x0, x1, ... in order,
  3. collapse whitespace.
Exact duplicates: equal normalised text. Near duplicates: character 5-gram Jaccard >= threshold.
Limitation: semantic equivalences (reordered hypotheses, different but equivalent formulations) are not
detected; see the leakage report for the complementary corpus checks.
"""
from __future__ import annotations

import hashlib
import re
from itertools import combinations

_PREFIX = re.compile(r"^\s*theorem\s+\S+")
_SUFFIX = re.compile(r":=\s*by\s*$|:=\s*$")
_BINDER = re.compile(r"[({\[]\s*([^():{}\[\]]+?)\s*:")
_WORD = r"(?<![\w.'₀-₉]){}(?![\w'₀-₉])"


def normalize_statement(stmt: str) -> str:
    s = _PREFIX.sub("", stmt.strip())
    s = _SUFFIX.sub("", s.strip())
    names: list[str] = []
    for m in _BINDER.finditer(s):
        for tok in m.group(1).split():
            if re.fullmatch(r"[^\W\d][\w'₀-₉]*", tok) and tok not in names:
                names.append(tok)
    # rename longest names first to avoid partial overlaps
    for i, n in sorted(enumerate(names), key=lambda t: -len(t[1])):
        s = re.sub(_WORD.format(re.escape(n)), f"x{i}", s)
    return " ".join(s.split())


def statement_key(stmt: str) -> str:
    return hashlib.sha256(normalize_statement(stmt).encode("utf-8")).hexdigest()


def char_ngrams(s: str, n: int = 5) -> set[str]:
    s = s.replace(" ", "")
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def find_duplicates(items: list[tuple[str, str, str]], threshold: float = 0.85) -> dict:
    """items: (problem_id, partition_label, statement). Returns exact and near-duplicate pairs."""
    norm = {pid: normalize_statement(st) for pid, _, st in items}
    part = {pid: lbl for pid, lbl, _ in items}
    by_key: dict[str, list[str]] = {}
    for pid, n in norm.items():
        by_key.setdefault(hashlib.sha256(n.encode("utf-8")).hexdigest(), []).append(pid)
    exact = [sorted(g) for g in by_key.values() if len(g) > 1]
    grams = {pid: char_ngrams(n) for pid, n in norm.items()}
    near = []
    exact_pairs = {tuple(sorted(p)) for g in exact for p in combinations(g, 2)}
    for a, b in combinations(sorted(norm), 2):
        if (a, b) in exact_pairs:
            continue
        j = jaccard(grams[a], grams[b])
        if j >= threshold:
            near.append({"a": a, "b": b, "jaccard": round(j, 4), "partition_a": part[a], "partition_b": part[b]})
    cross = [g for g in exact if len({part[p] for p in g}) > 1]
    return {"exact_groups": exact, "exact_cross_partition": cross, "near_pairs": near,
            "near_cross_partition": [p for p in near if p["partition_a"] != p["partition_b"]]}
