"""Provenance fingerprints binding derived artifacts and checkpoints to their exact inputs.

Every derived artifact name carries the first 12 hex characters of a fingerprint over its provenance
(Lean environment, Mathlib commit, configuration sections, dataset/statement fingerprints, code hashes).
Changing any input therefore yields a different artifact name; nothing derived from other inputs can be
reused by accident. Before reuse, the full provenance stored in the manifest is compared again.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .config import canonical_json
from .integrity import sha256_file

SRC = Path(__file__).resolve().parent


def fingerprint(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def code_hash(*relpaths: str) -> str:
    """SHA-256 over the given source files of this package (binds artifacts to the code that made them)."""
    h = hashlib.sha256()
    for rel in sorted(relpaths):
        p = SRC / rel if not Path(rel).is_absolute() else Path(rel)
        h.update(rel.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def lean_env_provenance(cfg, env_key: str) -> dict:
    cand = cfg["lean_envs"]["candidates"][env_key]
    return {"env_key": env_key, "repo": cand["repo"], "commit": cand["commit"],
            "toolchain": cand["expected_toolchain"],
            "header_sha256": hashlib.sha256(cfg["lean_envs"]["header"].encode("utf-8")).hexdigest()}


def statements_fingerprint(problems) -> str:
    return fingerprint(sorted((p.problem_id, p.statement_sha256) for p in problems))


def artifact_name(kind: str, env_key: str, prov: dict) -> str:
    return f"{kind}_{env_key}_{fingerprint(prov)[:12]}"
