"""Comparison of the primary miniF2F statements with other published copies.

* Goedel-Prover-V2 copy (cross-check): identical / differing / missing statements are reported.
* Numina corrected miniF2F-test (optional, pinned revision): each differing statement is classified as
    - "notation_only": equal after the documented notation normalisation below. NEVER excluded.
    - "substantive_candidate": differs after normalisation. Proposed for exclusion under the Stage 1 policy
      (published correction exists), but only applied after explicit manual approval in the split review.
  Statements are never edited.

Notation normalisation (documented, deliberately conservative):
  whitespace collapsed; `∑ x in s,` / `∏ x in s,` -> `∑ x ∈ s,` / `∏ x ∈ s,`; `->` -> `→`; `=>` -> `↦` in
  lambda expressions; `λ` -> `fun`. Anything else (parentheses, coercions, hypotheses) counts as substantive and
  goes to manual review, so equivalent-but-reformatted statements are never excluded silently.
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path

from .loaders import Problem, strip_header

NUMINA_REPO = "AI-MO/minif2f_test"   # served as project-numina/minif2f_test


def _ws(s: str) -> str:
    return " ".join(s.split())


_BIGOP_IN = re.compile(r"([∑∏][^,∈]*?)\s+in\s+")


def notation_normalize(s: str) -> str:
    s = _ws(s)
    s = _BIGOP_IN.sub(lambda m: m.group(1) + " ∈ ", s)
    s = s.replace("->", "→").replace("λ ", "fun ")
    s = re.sub(r"(fun [^=↦]*?)\s*=>", r"\1 ↦", s)
    return _ws(s)


def compare_copies(primary: list[Problem], other: dict[str, str], label: str) -> dict:
    prim = {p.name: strip_header(p.formal_statement) for p in primary}
    common = sorted(set(prim) & set(other))
    differing = []
    for n in common:
        if _ws(prim[n]) != _ws(other[n]):
            diff = "\n".join(difflib.unified_diff(prim[n].splitlines(), other[n].splitlines(),
                                                  "primary", label, lineterm="", n=0))
            kind = "notation_only" if notation_normalize(prim[n]) == notation_normalize(other[n]) \
                else "substantive_candidate"
            differing.append({"name": n, "kind": kind, "diff": diff})
    return {"label": label, "n_primary": len(prim), "n_other": len(other), "n_common": len(common),
            "identical": len(common) - len(differing), "differing": differing,
            "n_notation_only": sum(d["kind"] == "notation_only" for d in differing),
            "n_substantive_candidates": sum(d["kind"] == "substantive_candidate" for d in differing),
            "only_in_primary": sorted(set(prim) - set(other)), "only_in_other": sorted(set(other) - set(prim))}


def load_numina_test(cache_dir: str | Path, revision: str) -> dict[str, str]:
    """Load the pinned revision of AI-MO/minif2f_test (Colab only). Returns {name: statement}."""
    if not revision or len(revision) != 40:
        raise ValueError("A full 40-character Hugging Face revision must be pinned in configs/datasets.yaml")
    from huggingface_hub import snapshot_download  # optional dependency, imported lazily
    import pandas as pd

    root = Path(snapshot_download(repo_id=NUMINA_REPO, repo_type="dataset", revision=revision,
                                  cache_dir=str(cache_dir), allow_patterns=["*.parquet", "README.md"]))
    frames = [pd.read_parquet(p) for p in sorted(root.rglob("*.parquet"))]
    if not frames:
        raise FileNotFoundError(f"No parquet files found in {root}")
    df = pd.concat(frames, ignore_index=True)
    return {str(r["name"]): strip_header(str(r["formal_statement"])) for _, r in df.iterrows()}
