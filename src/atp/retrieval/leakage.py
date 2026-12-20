"""Leakage audits between benchmark statements and the Lean environment / retrieval corpus.

Checks (all are reported; none silently changes the data):
  L1 import accessibility — no module of the imported environment (header imports) belongs to Archive/,
     Counterexamples/ or a benchmark; Archive files are not importable by proofs (extra imports are rejected
     by the verifier).
  L2 Archive overlap — olympiad problems formalised in the Mathlib checkout's Archive/ that correspond to
     benchmark problems (informational: inaccessible through `import Mathlib`).
  L3 name matching — corpus/environment declarations whose names encode a benchmark identifier
     (e.g. imo_1964_p1, Imo1964Q1, putnam_1988_b1).
  L4 statement similarity — for every benchmark statement, BM25 candidates from the FULL imported environment
     are compared by normalised token-set similarity; candidates above a threshold are flagged for review.
  L5 (optional, Lean) `exact?` probe — whether a single library lemma closes the benchmark goal directly.
Limitations are documented in docs/KNOWN_ISSUES.md.
"""
from __future__ import annotations

import re
from pathlib import Path

from .bm25 import BM25Index, tokenize

_IMO_ARCHIVE = re.compile(r"Imo(\d{4})Q(\d+)", re.I)
_BENCH_ID = re.compile(r"(imo|putnam|aime|amc12[ab]?|amc|usamo)[_ ]?(\d{4})[_ ]?(?:p|q|a|b)?(\d+)?", re.I)


def accessibility_check(modules: list[str], forbidden_prefixes: list[str]) -> dict:
    bad = [m for m in modules if any(m == p or m.startswith(p + ".") for p in forbidden_prefixes)]
    bench = [m for m in modules if re.search(r"(?i)minif2f|putnam|imo\d{4}", m)]
    return {"n_modules": len(modules), "forbidden_modules_imported": bad, "benchmark_like_modules": bench,
            "ok": not bad and not bench}


def archive_overlap(mathlib_dir: str | Path, benchmark_names: list[str]) -> dict:
    root = Path(mathlib_dir)
    found = []
    names = set(benchmark_names)
    for folder in ("Archive", "Counterexamples"):
        base = root / folder
        if not base.exists():
            continue
        for f in sorted(base.rglob("*.lean")):
            m = _IMO_ARCHIVE.search(f.stem)
            if m:
                cand = f"imo_{m.group(1)}_p{m.group(2)}"
                if cand in names:
                    found.append({"file": f.relative_to(root).as_posix(), "benchmark": cand})
            text_hits = sorted({n for n in names if n in f.read_text(encoding="utf-8", errors="ignore")})
            for n in text_hits:
                found.append({"file": f.relative_to(root).as_posix(), "benchmark": n, "via": "text"})
    return {"overlaps": found, "n": len(found)}


def scan_imported_sources(mathlib_dir: str | Path, benchmark_names: list[str], imported_modules: list[str]) -> dict:
    """L0: search the source files of IMPORTED modules (Mathlib and its packages) for benchmark identifiers.

    Catches benchmark-specific files that a fork may have added to the importable library. Only modules that
    appear in the imported-module list are scanned, mapped to files under the checkout or .lake/packages.
    """
    root = Path(mathlib_dir)
    imported = set(imported_modules)
    names = sorted(set(benchmark_names), key=len, reverse=True)
    rx = re.compile(r"(?<![\w])(" + "|".join(re.escape(n) for n in names) + r")(?![\w])") if names else None
    search_roots = [root] + ([p for p in (root / ".lake" / "packages").iterdir() if p.is_dir()]
                             if (root / ".lake" / "packages").exists() else [])
    hits, scanned = [], 0
    for base in search_roots:
        for f in base.rglob("*.lean"):
            if ".lake" in f.relative_to(base).parts:
                continue
            mod = ".".join(f.relative_to(base).with_suffix("").parts)
            if mod not in imported:
                continue
            scanned += 1
            if rx is None:
                continue
            text = f.read_text(encoding="utf-8", errors="ignore")
            found = sorted(set(rx.findall(text)))
            if found:
                hits.append({"module": mod, "benchmarks": found[:20]})
    return {"modules_scanned": scanned, "hits": hits, "n_hits": len(hits)}


def bench_key(name: str) -> str | None:
    m = _BENCH_ID.search(name)
    if not m:
        return None
    comp, year, num = m.group(1).lower(), m.group(2), m.group(3) or ""
    return f"{comp}{year}{num}"


def name_matches(decl_names: list[str], benchmark_names: list[str]) -> list[dict]:
    keys: dict[str, list[str]] = {}
    for b in benchmark_names:
        k = bench_key(b)
        if k:
            keys.setdefault(k, []).append(b)
    out = []
    for d in decl_names:
        k = bench_key(d)
        if k and k in keys:
            out.append({"declaration": d, "benchmarks": keys[k]})
    return out


def _content_tokens(text: str) -> set[str]:
    stop = {"theorem", "by", "x", "fun", "true", "false"}
    return {t for t in tokenize(text) if t not in stop and not re.fullmatch(r"x\d+", t)}


def similarity(a: str, b: str) -> float:
    ta, tb = _content_tokens(a), _content_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def statement_similarity_flags(index: BM25Index, types, statements: dict[str, str],
                               k: int = 20, threshold: float = 0.8) -> list[dict]:
    """statements: {problem_id: normalised statement}; types: {decl_name: pretty type} for the indexed docs."""
    flags = []
    for pid, stmt in statements.items():
        for name, score in index.search(tokenize(stmt), k=k):
            sim = similarity(stmt, types.get(name, ""))
            if sim >= threshold:
                flags.append({"problem_id": pid, "declaration": name, "bm25": score, "similarity": round(sim, 4)})
    return flags
