"""Router features. `normalized_similarity` and `error_diversity` re-implement the features of Rognvaldsson et al.
(eth-sri/optimizing-lean-agents @ e6c7865, MIT): identifier normalisation + mean pairwise fuzzy ratio, and unique / total
error messages. The ratio equals rapidfuzz `fuzz.ratio`/100 (normalised indel similarity)."""
from __future__ import annotations

import re
from functools import lru_cache

_TACTICS = re.compile(r":=\s*by\b(.*?)(?=\n(?:theorem|lemma|def|axiom|noncomputable|section|end|#)|$)", re.S)
_HYPS = re.compile(r"\b(h[₀₁₂₃₄₅₆₇₈₉]*(?:_\w+)?|ih\w*)\b")
_DECL = re.compile(r"\b(\w+(?:_lemma\d+|_theorem)(?:_f\d+)?)\b")
_LET = re.compile(r"\blet\s+([A-Za-z_]\w*)\b")
_INTRO = re.compile(r"\b(?:intro|intros)[ \t]+((?:[A-Za-z_][A-Za-z₀₁₂₃₄₅₆₇₈₉_\w]*[ \t]*)+)")
_HAVE = re.compile(r"\b(?:have|let)\s+([A-Za-z_][A-Za-z₀₁₂₃₄₅₆₇₈₉_\w]*)\s*(?::|:=)")


@lru_cache(maxsize=20000)
def normalize_proof(code: str) -> str:
    code = "\n".join(b.strip() for b in _TACTICS.findall(code))
    code = re.sub(r"--.*$", "", code, flags=re.M)
    names: dict[str, str] = {}

    def ph(n, p):
        return names.setdefault(n, f"{p}{len(names)}")

    code = _DECL.sub(lambda m: ph(m.group(1), "DECL"), code)
    for m in _HAVE.finditer(code):
        ph(m.group(1), "L")
    for m in _INTRO.finditer(code):
        for n in m.group(1).split():
            ph(n, "I")
    for m in _LET.finditer(code):
        ph(m.group(1), "L")
    for n in sorted(names, key=len, reverse=True):
        code = re.sub(r"\b" + re.escape(n) + r"\b", names[n], code)
    code = _HYPS.sub("H", code)
    return re.sub(r"\n\s*\n", "\n", re.sub(r"[ \t]+", " ", code)).strip()


@lru_cache(maxsize=200000)
def ratio(a: str, b: str) -> float:
    """2*LCS/(|a|+|b|), bit-parallel."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    masks: dict[str, int] = {}
    for i, c in enumerate(a):
        masks[c] = masks.get(c, 0) | (1 << i)
    full, s = (1 << len(a)) - 1, (1 << len(a)) - 1
    for c in b:
        u = s & masks.get(c, 0)
        s = ((s + u) | (s - u)) & full
    lcs = len(a) - bin(s).count("1")
    return 2.0 * lcs / (len(a) + len(b))


def attempt_features(codes: list[str | None], errors: list[list[str]]) -> list[float]:
    """[normalized_similarity, error_diversity, 1/num_attempts] after len(codes) failed attempts on one target."""
    items = [x for x in (normalize_proof(c)[:6000] for c in codes if c) if x]
    sims = [ratio(items[i], items[j]) for i in range(len(items)) for j in range(i)]
    errs = [e.strip() for es in errors for e in es]
    return [sum(sims) / len(sims) if sims else 1.0, len(set(errs)) / len(errs) if errs else 0.0, 1.0 / max(1, len(codes))]
