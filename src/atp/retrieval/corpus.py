"""Build the retrieval corpus from the Lean extraction output with explicit, logged exclusion reasons."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

AUX_NAME = re.compile(r"(^|\.)(_[^.]*|proof_\d+|match_\d+|eq_\d+|_auxLemma.*|_cstage.*|_closed.*|_spec.*)$|"
                      r"\.(sizeOf_spec|inj|injEq|below|brecOn|binductionOn|ibelow|casesOn|recOn|noConfusionType|"
                      r"noConfusion)$")


def read_decls(path: str | Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{i}: invalid JSON line ({exc})") from exc


def exclusion_reason(rec: dict, cfg: dict, benchmark_names: set[str]) -> str | None:
    mod = rec.get("module", "")
    for pref in cfg["exclude_module_prefixes"]:
        if mod.startswith(pref):
            return f"module_excluded:{pref}"
    if not any(mod.startswith(p) for p in cfg["include_module_prefixes"]):
        return "module_not_included"
    if rec.get("kind") in cfg["exclude_kinds"]:
        return f"kind_excluded:{rec.get('kind')}"
    if AUX_NAME.search(rec["name"]):
        return "auxiliary_name"
    if rec.get("type") == "<pp-error>":
        return "pp_error"
    last = rec["name"].split(".")[-1].lower()
    if last in benchmark_names:
        return "benchmark_name_match"
    return None


def build_corpus(decls_path: str | Path, out_path: str | Path, cfg: dict, benchmark_names: set[str]) -> dict:
    """Write the filtered corpus (JSONL) and return statistics with counts per exclusion reason."""
    reasons: Counter = Counter()
    kinds: Counter = Counter()
    n_in = n_out = 0
    seen: set[str] = set()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for rec in read_decls(decls_path):
            n_in += 1
            r = exclusion_reason(rec, cfg, benchmark_names)
            if r is None and rec["name"] in seen:
                r = "duplicate_name"
            if r:
                reasons[r] += 1
                continue
            seen.add(rec["name"])
            kinds[rec.get("kind")] += 1
            keep = {"name": rec["name"], "kind": rec.get("kind"), "module": rec.get("module"),
                    "type": rec.get("type", "")}
            if cfg.get("include_docstrings", True) and rec.get("doc"):
                keep["doc"] = rec["doc"]
            fh.write(json.dumps(keep, ensure_ascii=False) + "\n")
            n_out += 1
    tmp.replace(out_path)
    return {"declarations_in": n_in, "corpus_size": n_out, "excluded_by_reason": dict(reasons),
            "kinds": dict(kinds)}
