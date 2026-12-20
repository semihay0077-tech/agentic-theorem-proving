"""Stage 8C data: pinned sources, loaders, eligibility rules, deterministic selection and frozen manifests.

No model output, solved label, reference proof or published success rate is read anywhere in this module. Statements are never
edited; the only changes are (a) the header normalisation that the frozen verifier interface requires (the common E1 import and
option lines followed by the benchmark's own `open` lines) and (b) appending `by` to ProofNet statements that end in `:=`."""
from __future__ import annotations

import datetime as _dt
import gzip
import json
import re
from collections import Counter
from pathlib import Path

from .. import pipeline as pl
from ..datasets import dedup, loaders, splits
from ..eventlog import JsonlCheckpoint
from ..integrity import atomic_write_bytes, atomic_write_json, read_json, sha256_bytes, sha256_file
from ..lean.messages import AuditStatus, classify_statement_audit
from ..lean.pool import BASE_HEADER
from ..provenance import fingerprint
from ..retrieval import leakage

SALT = "DSAI582-ATP-2026-stage8c"
PRIORITY = ["minif2f", "proofnet", "matholympiad"]          # earlier datasets win duplicate conflicts; also the run order
MOB_TARGET = 100
SOURCES = {
    "proofnet": {"url": "https://raw.githubusercontent.com/deepseek-ai/DeepSeek-Prover-V1.5/"
                        "2c4ba9119eef74d0d611f494261b2c5bae98c69a/datasets/proofnet.jsonl",
                 "revision": "deepseek-ai/DeepSeek-Prover-V1.5@2c4ba9119eef74d0d611f494261b2c5bae98c69a (same commit as miniF2F)",
                 "sha256": "4a4d4fd69f45d6180830f12a73adb8a7e04915f651f3fa44a2877082fe252132", "file": "proofnet.jsonl"},
    "matholympiad": {"url": "https://huggingface.co/datasets/Goedel-LM/MathOlympiadBench/resolve/"
                            "1397f5ece2baea32fc65c0a156d7670fc9842f5b/MOBench.jsonl",
                     "revision": "Goedel-LM/MathOlympiadBench@1397f5ece2baea32fc65c0a156d7670fc9842f5b",
                     "sha256": "f286b8942a7b9517be103139d2240adaeabbc1e5f195eb2817aacf9109b1bb95", "file": "MOBench.jsonl"},
}
NEVER_KEPT = ("solved", "lean4_code", "formal_proof", "proof")    # fields dropped on reading, never stored or shown


class DataError(RuntimeError):
    pass


def root(ws) -> Path:
    return Path(ws.cfg.drive_root) / "stage8c"


# ------------------------------------------------------------------ sources
def acquire(raw: Path, fetch=None) -> dict:
    from ..datasets.sources import fetch_bytes
    out = {}
    for k, s in SOURCES.items():
        f = raw / s["file"]
        if not f.exists() or sha256_file(f) != s["sha256"]:
            data = (fetch or fetch_bytes)(s["url"])
            if sha256_bytes(data) != s["sha256"]:
                raise DataError(f"{k}: checksum differs from the pinned revision ({sha256_bytes(data)}). Nothing was changed.")
            atomic_write_bytes(f, data)
        out[k] = {"revision": s["revision"], "sha256": s["sha256"], "url": s["url"]}
    return out


def _rows(path: Path) -> list[dict]:
    return [{k: v for k, v in json.loads(x).items() if k not in NEVER_KEPT} for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def norm_header(opens: list[str]) -> str:
    """E1 base header plus the benchmark's `open` lines (exact duplicates removed, order kept)."""
    seen = []
    for o in (x.strip() for x in opens):
        if o and o not in seen:
            seen.append(o)
    if any(not o.startswith("open ") for o in seen):
        raise DataError(f"only `open` lines may follow the common header: {seen}")
    return BASE_HEADER + "\n\n" + "\n".join(seen) + "\n\n"


def _rec(dataset, name, rid, split, header, origin, stmt, category, extra) -> dict:
    loaders._check_statement(stmt, name, rid)
    return {"problem_id": f"{dataset}/{rid}", "dataset": dataset, "name": name, "source_key": dataset, "source_split": split,
            "header": header, "header_origin": origin, "formal_statement": stmt, "statement_sha256": sha256_bytes(stmt.encode()),
            "category": category, "extra": extra}


def source_ids(rows: list[dict], dataset: str) -> tuple[list, dict]:
    """Collision-free record ids (hotfix 1). ProofNet names are textbook exercise numbers, so different books share a name
    (e.g. three different `exercise_5_1`). A name used by one record keeps it as id; a name shared by records with different
    content gets `__` + the first 8 hex digits of sha256(source header + "\\n" + source statement). A record whose name, header and
    statement all equal an earlier one is a repeated record: it gets None and an exclusion (the first one is kept)."""
    n = Counter(r["name"] for r in rows)
    ids, excluded, seen = [], {}, {}
    for r in rows:
        if n[r["name"]] == 1:
            ids.append(r["name"])
            continue
        rid = f"{r['name']}__{sha256_bytes((r.get('header', '') + chr(10) + r['formal_statement']).encode())[:8]}"
        if rid in seen:
            ids.append(None)
            excluded[f"{dataset}/{rid}#repeat{len([k for k in excluded if k.startswith(dataset + '/' + rid)]) + 2}"] = \
                f"repeated_source_record_of:{dataset}/{rid}"
            continue
        seen[rid] = True
        ids.append(rid)
    return ids, excluded


def _src(rid: str, name: str) -> dict:
    return {} if rid == name else {"source_id": name, "id_disambiguation": "name shared by different source records; suffix = sha256(header+statement)[:8]"}


def load_proofnet(path: Path) -> tuple[list[dict], dict]:
    out, excluded = [], {}
    rows = [r for r in _rows(path) if r["split"] == "test"]
    ids, excluded = source_ids(rows, "proofnet")
    for r, rid in zip(rows, ids):
        if rid is None:
            continue
        if not re.match(r"\s*theorem\s", r["formal_statement"]):
            excluded[f"proofnet/{rid}"] = "not_a_theorem_statement (def: a construction, not a proposition)"
            continue
        lines = [x for x in r["header"].splitlines() if x.strip()]
        if lines[0].strip() != "import Mathlib":
            raise DataError(f"proofnet/{rid}: unexpected header {r['header'][:80]!r}")
        stmt = r["formal_statement"].rstrip()
        if re.search(r":=\s*by$", stmt):
            changed = False
        elif stmt.endswith(":="):
            stmt, changed = stmt + " by", True
        else:
            raise DataError(f"proofnet/{rid}: statement does not end with `:=`")
        if any(not x.strip().startswith("open ") for x in lines[1:]):
            excluded[f"proofnet/{rid}"] = "definitions_in_header_not_supported_by_frozen_verifier"
            continue
        out.append(_rec("proofnet", r["name"], rid, "test", norm_header(lines[1:]), "proofnet_record_opens_on_E1_base", stmt,
                        "proofnet", {"informal_prefix": r.get("informal_prefix"), "original_header": r["header"],
                                     "appended_by": changed, "original_statement_sha256": sha256_bytes(r["formal_statement"].encode()),
                                     **_src(rid, r["name"])}))
    return out, excluded


def mob_source(name: str) -> str:
    return "imo" if re.match(r"Imo\d", name) else "imo_shortlist" if name.startswith("imo_sl") else "usamo" if name.startswith("Usa") else "other"


def load_matholympiad(path: Path) -> tuple[list[dict], dict]:
    """All candidates; those whose statement needs own definitions or notation before the theorem are returned as excluded."""
    out = []
    rows = _rows(path)
    ids, excluded = source_ids(rows, "matholympiad")
    for r, rid in zip(rows, ids):
        if rid is None:
            continue
        st = r["formal_statement"]
        m = re.search(r"^\s*theorem\s+([^\s(:]+)", st, re.M)
        pre = re.sub(r"/-.*?-/", "", st[:m.start()], flags=re.S) if m else ""
        lines = [x.strip() for x in pre.splitlines() if x.strip()]
        if not m or any(not x.startswith("open ") for x in lines):
            excluded[f"matholympiad/{rid}"] = "definitions_or_notation_before_theorem_not_supported_by_frozen_verifier"
            continue
        if "".join(r["header"].split()) != "".join((BASE_HEADER + "open BigOperators Real Nat Topology Rat").split()):
            excluded[f"matholympiad/{rid}"] = "header_differs_from_E1"
            continue
        stmt = st[m.start():].rstrip()
        if not re.search(r":=\s*by\s+sorry$", stmt):
            excluded[f"matholympiad/{rid}"] = "statement_does_not_end_with_by_sorry"
            continue
        stmt = re.sub(r"\s+sorry$", "", stmt)
        out.append(_rec("matholympiad", m.group(1), rid, "test", norm_header(["open BigOperators Real Nat Topology Rat", *lines]),
                        "matholympiad_record" + ("_plus_statement_opens" if lines else ""), stmt, r["category"],
                        {"informal_prefix": r.get("informal_prefix"), "competition_group": mob_source(r["name"]), "tags": r.get("tags"),
                         **_src(rid, r["name"])}))
    return out, excluded


# ------------------------------------------------------------------ rules that do not need Lean
def comp_keys(*names: str) -> set:
    return {k for n in names if n for k in [leakage.bench_key(n)] if k}


def duplicate_rules(existing: list[dict], new: list[dict], threshold: float) -> dict:
    """Exact (normalised) duplicates, near duplicates (5-gram Jaccard) and the same competition problem, against all Stage 2
    problems (any split, excluded ones too) and against new problems of a higher-priority dataset (or earlier in the same)."""
    norm = lambda r: dedup.normalize_statement(loaders.strip_header(r["formal_statement"]))  # noqa: E731
    ref = [(r["problem_id"], norm(r), comp_keys(r["name"], r["problem_id"].split("/", 1)[1])) for r in existing]
    ref = [(p, n, dedup.char_ngrams(n), k) for p, n, k in ref]
    out = {}
    order = sorted(new, key=lambda r: (PRIORITY.index(r["dataset"]), r["problem_id"]))
    for r in order:
        n = norm(r)
        g, k = dedup.char_ngrams(n), comp_keys(r["name"], r["problem_id"].split("/", 1)[1])
        for p, n2, g2, k2 in ref:
            if p == r["problem_id"]:                              # a record is never its own duplicate (hotfix 1)
                continue
            if n == n2:
                out[r["problem_id"]] = f"exact_duplicate_of:{p}"
            elif k & k2:
                out[r["problem_id"]] = f"same_competition_problem_as:{p}"
            elif (j := dedup.jaccard(g, g2)) >= threshold:
                out[r["problem_id"]] = f"near_duplicate_of:{p}:{j:.3f}"
            if r["problem_id"] in out:
                break
        if r["problem_id"] not in out:
            ref.append((r["problem_id"], n, g, k))
    return out


# ------------------------------------------------------------------ original miniF2F pool
def minif2f_rest(ws, frozen: dict) -> tuple[list[dict], dict]:
    """The miniF2F test pool of Stage 2 (same audit, exclusions and review decisions) minus the 100 frozen test problems.
    Refuses unless the frozen 100 are reproduced exactly from that pool."""
    probs = pl.load_problems(ws)
    eligible, _, _ = pl._rule_based_exclusions(ws, "E1", probs)
    pool = [p for p in probs if p.dataset == "minif2f" and p.source_split == "test" and p.problem_id in eligible
            and p.problem_id not in frozen["excluded"]]
    chosen = [x for x in frozen["test"] if x.startswith("minif2f/")]
    again = splits.stratified_select([(p.problem_id, p.category) for p in pool], len(chosen), frozen["salt"])
    check = {"pool": len(pool), "pool_in_manifest": frozen["pool_sizes"]["minif2f"]["test"], "frozen_test_reproduced": again == chosen}
    if len(pool) != check["pool_in_manifest"] or not check["frozen_test_reproduced"]:
        raise DataError(f"The Stage 2 miniF2F test pool could not be reproduced: {check}. Nothing was frozen.")
    rest = sorted((p for p in pool if p.problem_id not in set(chosen)), key=lambda p: splits.hash_rank(SALT, p.problem_id))
    return [p.to_dict() for p in rest], check


# ------------------------------------------------------------------ Lean audit (statements only, never a proof)
def lean_audit(recs: list[dict], check, ck_path: Path, timeout: float, printer=print) -> dict:
    """`check(code, timeout, header)` = the verifier's REPL pool. `set_option autoImplicit false` exposes auto-bound names."""
    ids = [r["problem_id"] for r in recs]
    if len(ids) != len(set(ids)):
        raise DataError(f"duplicate problem ids given to the Lean audit: {sorted(k for k, v in Counter(ids).items() if v > 1)}")
    ck = JsonlCheckpoint(ck_path)
    have = ck.records()
    out, migrated = {}, 0
    for i, r in enumerate(recs, 1):
        tail = f"::{r['statement_sha256']}::{sha256_bytes(r['header'].encode())[:12]}"
        key = r["problem_id"] + tail
        old = f"{r['dataset']}/{r['extra']['source_id']}{tail}" if r.get("extra", {}).get("source_id") else None
        if key not in have and old in have:                       # same statement and header audited under the source id
            have[key] = ck.add(key, problem_id=r["problem_id"], status=have[old]["status"], errors=have[old].get("errors", []),
                               migrated_from=old)
            migrated += 1
        if key not in have:
            code = "set_option autoImplicit false in\n" + r["formal_statement"].rstrip() + "\n  sorry"
            resp = check(code, timeout, r["header"])
            if resp.timeout or resp.failure:
                resp = check(code, 3 * timeout, r["header"])
            st = classify_statement_audit(resp)
            have[key] = ck.add(key, problem_id=r["problem_id"], status=st.value,
                               errors=[m.data[:500] for m in resp.errors][:3] + ([resp.failure[:300]] if resp.failure else []))
        out[r["problem_id"]] = have[key]["status"]
        if i % 25 == 0 or i == len(recs):
            printer(f"      Lean statement audit {i}/{len(recs)}: " + str(dict(Counter(out.values())))
                    + (f" ({migrated} reused under a new id)" if migrated else ""))
    if len(out) != len(recs):
        raise DataError("The Lean audit did not give one outcome per record.")
    return out


def validate(original: list[dict], new: list[dict], stage2: list[dict], frozen: dict, audit: dict, schedule_datasets) -> dict:
    """Checks before anything is frozen (hotfix 1). Raises DataError; nothing is written in that case."""
    norm = lambda r: dedup.normalize_statement(loaders.strip_header(r["formal_statement"]))  # noqa: E731
    ids = [r["problem_id"] for r in original + new]
    bad = {"duplicate_ids": sorted(k for k, v in Counter(ids).items() if v > 1)}
    nn = {}
    for r in original + new:
        nn.setdefault(norm(r), []).append(r["problem_id"])
    orig = {r["problem_id"] for r in original}                   # the original 143 are frozen as they are; groups with a new one count
    bad["exact_duplicate_statements"] = [v for v in nn.values() if len(v) > 1 and set(v) - orig]
    held = set(frozen.get("dev", [])) | set(frozen.get("pilot", [])) if isinstance(frozen.get("dev"), list) else set()
    for part in ("dev", "pilot"):
        v = frozen.get(part)
        if isinstance(v, dict):
            held |= {x for xs in v.values() for x in xs}
    newids = {r["problem_id"] for r in new}
    bad["new_in_original_143"] = sorted(newids & orig)
    bad["new_in_dev_or_pilot"] = sorted(newids & held)
    s2 = {norm(p): p["problem_id"] for p in stage2 if p["problem_id"] not in newids}
    bad["new_statement_equals_other_stage2_problem"] = sorted(r["problem_id"] for r in new if norm(r) in s2)
    ok = AuditStatus.ELABORATES_WITH_PLACEHOLDER.value
    bad["included_without_passing_audit"] = sorted(r["problem_id"] for r in new if r["dataset"] != "minif2f" and audit.get(r["problem_id"]) != ok)
    bad["dataset_not_scheduled"] = sorted({r["dataset"] for r in new} - set(schedule_datasets))
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise DataError(f"Validation failed; nothing was frozen: {json.dumps(bad)[:2000]}")
    return {"unique_ids": len(ids), "exact_duplicate_statements": 0, "overlap_with_original_143": 0, "overlap_with_dev_or_pilot": 0,
            "every_new_benchmark_problem_passed_lean_audit": True, "all_datasets_scheduled": True}


# ------------------------------------------------------------------ manifests
def protect(path: Path, doc: dict) -> dict:
    """Write once; a later call must produce identical content."""
    if path.exists():
        old = read_json(path)
        if old["fingerprint"] != doc["fingerprint"]:
            raise DataError(f"{path.name} is frozen with other content; it is never overwritten (recomputed {doc['fingerprint'][:16]}).")
        return old
    atomic_write_json(path, doc)
    return doc


def manifest(kind: str, recs: list[dict], extra: dict | None = None) -> dict:
    ids = [r["problem_id"] for r in recs]
    if len(ids) != len(set(ids)):
        raise DataError(f"duplicate problem ids in the {kind} manifest")
    body = {"kind": kind, "problems": recs, "counts": dict(Counter(r["dataset"] for r in recs)), **(extra or {})}
    return {**body, "fingerprint": fingerprint({"kind": kind, "ids": ids, "statements": [r["statement_sha256"] for r in recs],
                                                "headers": [r["header"] for r in recs]})}


def select_matholympiad(eligible: list[dict], n: int = MOB_TARGET) -> list[str]:
    """Stratified by category and competition group, ranked by a salted hash of the id. Nothing else is read."""
    return splits.stratified_select([(r["problem_id"], f"{r['category']}|{r['extra']['competition_group']}") for r in eligible], n,
                                    SALT + ":matholympiad")


def build(ws, check=None, printer=print, decls=None, scan=None) -> dict:
    """CPU preparation. `check` = REPL check function (Lean); `decls` = iterable of environment declaration names."""
    d = root(ws)
    frozen_new = d / "manifests" / "new_problems.json"
    if frozen_new.exists():
        printer("[8C] Manifests already frozen; nothing is recomputed.")
        return read_json(d / "manifests" / "preparation_report.json")
    if (d / "experiments").exists() and any((d / "experiments").rglob("part-*")):
        raise DataError("Stage 8C results exist without a frozen manifest. Nothing was frozen.")
    raw = d / "raw"
    src = acquire(raw)
    printer(f"[8C 1/6] Sources pinned and verified: {', '.join(k + ' ' + v['sha256'][:12] for k, v in src.items())}")
    frozen = read_json(ws.artifacts.path("splits_frozen") / "split_manifest.json")
    from .. import stage2_final
    original = stage2_final.load_split(ws, "test")
    mf, mf_check = minif2f_rest(ws, frozen)
    pn, excluded = load_proofnet(raw / SOURCES["proofnet"]["file"])
    n_pn = len(pn) + len(excluded)
    mob, ex_mob = load_matholympiad(raw / SOURCES["matholympiad"]["file"])
    n_mob = len(mob) + len(ex_mob)
    excluded.update(ex_mob)
    printer(f"[8C 2/6] Candidates: miniF2F {len(mf)} (pool {mf_check['pool']} minus the frozen 100), ProofNet test {n_pn} ({n_pn - len(pn)} are definitions), "
            f"MathOlympiadBench {n_mob} ({len(ex_mob)} need own definitions or another header)")
    stage2 = [p.to_dict() for p in pl.load_problems(ws)]
    # miniF2F keeps its Stage 2 duplicate decisions; it is in `stage2` as reference, so ProofNet/MOB are compared with it (hotfix 1:
    # passing it as a candidate made every miniF2F record an "exact duplicate" of itself in the report)
    excluded.update(duplicate_rules(stage2, pn + mob, ws.cfg["leakage"]["near_duplicate_jaccard"]))
    if decls is not None:
        by_name = {}
        for r in pn + mob:
            by_name.setdefault(r["name"], []).append(r["problem_id"])
        for x in leakage.name_matches(list(decls), list(by_name)):
            for b in x["benchmarks"]:
                for pid in by_name[b]:
                    excluded.setdefault(pid, f"benchmark_identifier_in_environment:{x['declaration']}")
    if scan is not None:                                          # L0: benchmark identifiers in imported Mathlib sources
        by_name = {}
        for r in pn + mob:
            by_name.setdefault(r["name"], []).append(r["problem_id"])
        for h in scan(list(by_name))["hits"]:
            for b in h["benchmarks"]:
                for pid in by_name.get(b, []):
                    excluded.setdefault(pid, f"benchmark_identifier_in_imported_source:{h['module']}")
    printer(f"[8C 3/6] Duplicate and name rules: {dict(Counter(v.split(':')[0] for v in excluded.values()))}")
    todo = [r for r in pn + mob if r["problem_id"] not in excluded]
    audit = {}
    if check is not None:
        audit = lean_audit(todo, check, d / "audit" / "statement_audit.jsonl", ws.cfg["lean"]["statement_timeout_s"], printer)
        for pid, st in audit.items():
            if st != AuditStatus.ELABORATES_WITH_PLACEHOLDER.value:
                excluded.setdefault(pid, f"lean_statement_audit:{st}")
    elif todo:
        raise DataError("The Lean statement audit is required before freezing.")
    ok = lambda rs: [r for r in rs if r["problem_id"] not in excluded]  # noqa: E731
    pn_ok, mob_ok = ok(pn), ok(mob)
    mob_sel = select_matholympiad(mob_ok)
    pick = set(mob_sel)
    new = mf + sorted(pn_ok, key=lambda r: splits.hash_rank(SALT, r["problem_id"])) + \
        sorted((r for r in mob_ok if r["problem_id"] in pick), key=lambda r: splits.hash_rank(SALT, r["problem_id"]))
    printer(f"[8C 4/6] Eligible: ProofNet {len(pn_ok)}/{n_pn}, MathOlympiadBench {len(mob_ok)} (selected {len(mob_sel)})")
    rules = {"R1": "statement must elaborate with autoImplicit false under the E1 environment (one retry with 3x timeout)",
             "R2": "exact normalised duplicate of any Stage 2 problem or a higher-priority new problem",
             "R3": f"near duplicate, character 5-gram Jaccard >= {ws.cfg['leakage']['near_duplicate_jaccard']}",
             "R4": "same competition problem identifier (e.g. imo 1959 p1) as an earlier problem",
             "R5": "benchmark identifier encoded in a declaration name of the E1 environment, or the theorem name in an imported source file",
             "R0": "ProofNet entries stated as `def` (constructions) are not theorems",
             "R6": "statements that need own definitions or notation before the theorem or in the header (frozen verifier interface accepts only `open` lines)",
             "miniF2F": "Stage 2 eligibility, exclusions and approved review decisions unchanged"}
    rules["IDS"] = ("a source name shared by records with different content gets `__` + sha256(source header + newline + source "
                    "statement)[:8]; the source name is kept in extra.source_id (hotfix 1)")
    check_rep = validate(original, new, stage2, frozen, audit, [b for b in PRIORITY])
    disamb = {r["problem_id"]: r["extra"]["source_id"] for r in pn + mob if r["extra"].get("source_id")}
    meta = {"salt": SALT, "sources": src, "rules": rules, "hotfix": "stage8c_hotfix1"}
    docs = {
        "original_143": manifest("original_143", original, {"stage2_split_fingerprint": frozen["fingerprint"]}),
        "new_problems": manifest("new_problems", new, meta),
        "expanded": manifest("expanded", original + new, meta)}
    if len(docs["original_143"]["problems"]) != 143:
        raise DataError("The original test manifest does not have 143 problems.")
    rep = {"minif2f_check": mf_check, "excluded": excluded, "lean_audit": audit,
           "counts": {"original": docs["original_143"]["counts"], "new": docs["new_problems"]["counts"],
                      "expanded": docs["expanded"]["counts"]},
           "candidates": {"minif2f": len(mf), "proofnet": n_pn, "matholympiad": n_mob},
           "excluded_by_rule": {f"{a}: {b}": n for (a, b), n in Counter((k.split("/")[0], v.split(":")[0]) for k, v in excluded.items()).items()},
           "fingerprints": {k: v["fingerprint"] for k, v in docs.items()}, "validation": check_rep, "disambiguated_ids": disamb,
           "utc": _dt.datetime.utcnow().isoformat() + "Z", **meta}
    for k in ("original_143", "expanded"):
        protect(d / "manifests" / f"{k}.json", docs[k])
    atomic_write_json(d / "manifests" / "preparation_report.json", rep)
    protect(frozen_new, docs["new_problems"])                      # written last: its presence means "frozen"
    printer(f"[8C 5/6] FROZEN new problems: {docs['new_problems']['counts']} | expanded {docs['expanded']['counts']} "
            f"| fingerprint {docs['new_problems']['fingerprint'][:16]}")
    return rep


def load_manifest(ws, kind: str = "new_problems") -> dict:
    p = root(ws) / "manifests" / f"{kind}.json"
    if not p.exists():
        raise DataError("The Stage 8C manifest is not frozen yet. Run stage8c_prepare.py first.")
    doc = read_json(p)
    if manifest(kind, doc["problems"])["fingerprint"] != doc["fingerprint"]:
        raise DataError(f"{p.name} does not match its fingerprint.")
    return doc


def environment_names(ws) -> list[str]:
    """Declaration names of the E1 environment (Stage 2 artifact)."""
    name = pl.decls_name(ws, "E1")
    gz = ws.artifacts.path(name) / "decls.jsonl.gz"
    with gzip.open(gz, "rt", encoding="utf-8") as fh:
        return [json.loads(x)["name"] for x in fh if x.strip()]
