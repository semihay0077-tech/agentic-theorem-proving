"""Deterministic, outcome-independent split preparation.

Pools (after compile audit and pre-registered exclusions):
  miniF2F    dev  = source split "valid";   test pool = source split "test"
  PutnamBench dev = Rognvaldsson et al. "train" (42); test = their "test" (43)
Selection inside a pool: order by SHA-256("<salt>:<problem_id>"), stratified by category with
largest-remainder proportional allocation. Pilot problems are drawn from dev pools only and are a subset
of dev. No model output is used anywhere in this module.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict

from ..config import canonical_json


def hash_rank(salt: str, pid: str) -> str:
    return hashlib.sha256(f"{salt}:{pid}".encode("utf-8")).hexdigest()


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder proportional allocation of n items over strata, capped by stratum size."""
    total = sum(counts.values())
    if n >= total:
        return dict(counts)
    quotas = {k: n * c / total for k, c in counts.items()}
    alloc = {k: min(counts[k], math.floor(q)) for k, q in quotas.items()}
    rest = n - sum(alloc.values())
    order = sorted(counts, key=lambda k: (-(quotas[k] - math.floor(quotas[k])), k))
    while rest > 0:
        progressed = False
        for k in order:
            if rest == 0:
                break
            if alloc[k] < counts[k]:
                alloc[k] += 1
                rest -= 1
                progressed = True
        if not progressed:
            break
    return alloc


def stratified_select(items: list[tuple[str, str]], n: int, salt: str) -> list[str]:
    """items: (problem_id, category). Returns selected ids in hash-rank order."""
    strata: dict[str, list[str]] = defaultdict(list)
    for pid, cat in items:
        strata[cat].append(pid)
    for cat in strata:
        strata[cat].sort(key=lambda pid: hash_rank(salt, pid))
    alloc = allocate({k: len(v) for k, v in strata.items()}, n)
    chosen = [pid for cat in sorted(strata) for pid in strata[cat][:alloc.get(cat, 0)]]
    return sorted(chosen, key=lambda pid: hash_rank(salt, pid))


def build_splits(problems: list, eligible: set[str], excluded: dict[str, str], sel_cfg: dict) -> dict:
    """problems: list[Problem]; eligible: ids passing the audit; excluded: {id: reason} pre-registered exclusions.

    Returns a dict with dev/pilot/test id lists, pool sizes, shortfalls and allocation details.
    """
    salt = sel_cfg["salt"]
    pools: dict[tuple[str, str], list] = defaultdict(list)
    for p in problems:
        if p.problem_id not in eligible or p.problem_id in excluded:
            continue
        role = "dev" if p.source_split in ("valid", "train") else "test"
        pools[(p.dataset, role)].append(p)

    result = {"salt": salt, "dev": [], "pilot": [], "test": [], "pool_sizes": {}, "shortfalls": [],
              "allocation": {}}
    for ds in ("minif2f", "putnambench"):
        dev_pool = pools[(ds, "dev")]
        test_pool = pools[(ds, "test")]
        result["pool_sizes"][ds] = {"dev": len(dev_pool), "test": len(test_pool)}
        dev_ids = sorted(p.problem_id for p in dev_pool)
        result["dev"].extend(dev_ids)
        n_pilot = sel_cfg["pilot"][ds]
        n_test = sel_cfg["test"][ds]
        pilot = stratified_select([(p.problem_id, p.category) for p in dev_pool], n_pilot, salt)
        test = stratified_select([(p.problem_id, p.category) for p in test_pool], n_test, salt)
        for part, want, got in (("pilot", n_pilot, len(pilot)), ("test", n_test, len(test))):
            if got < want:
                result["shortfalls"].append({"dataset": ds, "partition": part, "target": want, "available": got})
        result["pilot"].extend(pilot)
        result["test"].extend(test)
        cats = defaultdict(lambda: defaultdict(int))
        for p in test_pool:
            if p.problem_id in set(test):
                cats["test"][p.category] += 1
        for p in dev_pool:
            if p.problem_id in set(pilot):
                cats["pilot"][p.category] += 1
        result["allocation"][ds] = {k: dict(v) for k, v in cats.items()}
    assert not set(result["pilot"]) - set(result["dev"]), "pilot must be a subset of dev"
    assert not set(result["dev"]) & set(result["test"]), "dev and test must be disjoint"
    result["fingerprint"] = hashlib.sha256(canonical_json(
        {k: result[k] for k in ("salt", "dev", "pilot", "test")}).encode("utf-8")).hexdigest()
    return result
