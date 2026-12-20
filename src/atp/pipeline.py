"""Stage 2 pipeline steps called by notebooks/01_Environment_and_Dataset_Preparation.ipynb (Rev1).

Principles:
  * idempotent & restartable: persistent artifacts on Drive are reused only if COMPLETE, checksum-valid and
    their stored provenance equals the expected provenance (env, Mathlib commit, configs, dataset and statement
    fingerprints, code hashes);
  * fail fast: steps raise StepError with an actionable message; the StatusTracker (status.py) blocks dependent
    steps;
  * no model weights, no GPU.
"""
from __future__ import annotations

import datetime as _dt
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import envinfo
from .artifacts import ArtifactStore, Status
from .config import REPO_ROOT, Config, config_hash
from .datasets import audit as audit_mod
from .datasets import corrections, dedup, loaders, sources, splits
from .eventlog import EventLog, JsonlCheckpoint, setup_logging
from .integrity import atomic_write_json, atomic_write_text, dir_size_bytes, human_bytes, read_json, sha256_file
from .lean import toolchain as tc
from .lean.messages import parse_exact_probe
from .lean.repl import LeanRepl
from .lean.snapshots import BuildSnapshots
from .provenance import artifact_name, code_hash, fingerprint, lean_env_provenance, statements_fingerprint
from .retrieval import corpus as corpus_mod
from .retrieval import leakage
from .retrieval.bm25 import BM25Index, document_tokens, tokenize
from .status import IN_PROGRESS, PENDING_REVIEW, StatusTracker

# Planning estimates (NOT measurements), used only for the storage plan shown to the user.
STORAGE_ESTIMATES = {"datasets": 50 * 2**20, "reports_logs": 200 * 2**20, "retrieval": 1 * 2**30,
                     "lean_build_archive_x2_during_replacement": 8 * 2**30}


class StepError(RuntimeError):
    """Raised with an actionable message for the notebook user."""


# Stage 3-5 code and configuration do not influence Stage 2 results, so they are not part of the fingerprint that
# Stage 2 status records are bound to.
STAGE35_PATHS = ("src/atp/agent/", "src/atp/experiment/", "src/atp/model/", "src/atp/lean/verify.py",
                 "src/atp/lean/pool.py", "configs/agent.yaml", "configs/experiments/")


def package_fingerprint() -> str:
    files = sorted(str(p.relative_to(REPO_ROOT)).replace("\\", "/")
                   for d in ("src/atp", "configs", "lean") for p in (REPO_ROOT / d).rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    files = [f for f in files if not f.startswith(STAGE35_PATHS)]
    return fingerprint({f: sha256_file(REPO_ROOT / f) for f in files})


@dataclass
class Workspace:
    cfg: Config

    def __post_init__(self):
        d, l = self.cfg.drive_root, self.cfg.local_root
        self.artifacts = ArtifactStore(d / "artifacts")
        self.datasets_dir = d / "datasets"
        self.reports_dir = d / "reports"
        self.review_dir = d / "review"
        self.logs_dir = d / "logs"
        self.lean_dir = l / "lean"
        self.tmp_dir = l / "tmp"
        self.events = EventLog(self.logs_dir / "events.jsonl")
        self.log = setup_logging(self.logs_dir, "atp")
        self.package_fp = package_fingerprint()
        self.status = StatusTracker(self.reports_dir / "stage2_status.json", self.package_fp)

    def init(self) -> dict:
        for p in (self.artifacts.root, self.datasets_dir, self.reports_dir, self.review_dir, self.logs_dir,
                  self.lean_dir, self.tmp_dir):
            p.mkdir(parents=True, exist_ok=True)
        info = {"initialised_utc": _dt.datetime.utcnow().isoformat() + "Z", "config_hash": self.cfg.hash(),
                "package_fingerprint": self.package_fp, "drive_root": str(self.cfg.drive_root),
                "local_root": str(self.cfg.local_root)}
        atomic_write_json(self.reports_dir / "workspace.json", info)
        self.events.append("workspace_init", **info)
        return info

    def report(self, name: str, obj: dict) -> Path:
        path = self.reports_dir / f"{name}.json"
        atomic_write_json(path, obj)
        self.events.append("report_written", report=name)
        return path

    def read_report(self, name: str) -> dict:
        p = self.reports_dir / f"{name}.json"
        if not p.exists():
            raise StepError(f"Required report {p.name} is missing; run the section that produces it first.")
        return read_json(p)

    def mathlib_dir(self, env_key: str) -> Path:
        return self.lean_dir / env_key / "mathlib4"

    def reuse(self, name: str, prov: dict) -> dict | None:
        """Return the manifest of a reusable artifact, None if it must be (re)built.

        COMPLETE + identical provenance -> reuse. PARTIAL/CORRUPT -> deleted (never reused) and rebuilt.
        """
        st = self.artifacts.status(name, deep=True)
        if st == Status.COMPLETE:
            man = self.artifacts.manifest(name)
            if man["metadata"].get("provenance") != prov:
                raise StepError(f"Artifact {name} exists but its stored provenance differs from the expected one. "
                                "Refusing to reuse it. Delete it from Drive (artifacts/) to rebuild.")
            return man
        if st in (Status.PARTIAL, Status.CORRUPT):
            self.events.append("artifact_discarded", artifact=name, status=st.value)
            self.log.warning("Artifact %s is %s; it will not be reused and is rebuilt.", name, st.value)
            self.artifacts.invalidate(name)
        return None


# ===================================================================== environment & storage
def step_environment(ws: Workspace) -> dict:
    snap = envinfo.snapshot([ws.cfg.drive_root, ws.cfg.local_root, "/content"])
    drive = envinfo.disk_info(ws.cfg.drive_root)
    plan = envinfo.storage_plan(drive["free"] if drive else None, STORAGE_ESTIMATES)
    rep = {"snapshot": snap, "drive": drive, "storage_plan": plan, "storage_estimates_are_estimates": True,
           "artifact_usage_bytes": ws.artifacts.usage_bytes(),
           "peak_storage_note": "Replacing a Lean snapshot temporarily needs room for the old AND the new archive "
                                "on Drive, plus one archive on local disk."}
    ws.report("env_snapshot", rep)
    return rep


# ===================================================================== Lean toolchain & Mathlib
def _verify_checkout(ws: Workspace, env_key: str) -> dict:
    mdir = ws.mathlib_dir(env_key)
    if not mdir.exists():
        raise StepError(f"No Lean checkout for {env_key}; run Section 5-6 first.")
    prov = tc.read_provenance(mdir)
    problems = tc.verify_provenance(prov, ws.cfg["lean_envs"]["candidates"][env_key])
    if problems:
        raise StepError(f"Local checkout for {env_key} does not match configs/lean_envs.yaml: {problems}")
    return prov


def _repl_ok(mdir: Path) -> tuple[bool, str]:
    r = subprocess.run([str(tc.ELAN_BIN / "lake"), "exe", "repl"], cwd=mdir, input='{"cmd": "#eval 1"}\n\n',
                       capture_output=True, text=True, timeout=3600, env=tc._env())
    return ('"env"' in r.stdout), (r.stdout[-400:] + r.stderr[-800:])


def step_lean_setup(ws: Workspace, env_key: str, build_chunk_seconds: float = 3 * 3600, printer=print) -> dict:
    cand = ws.cfg["lean_envs"]["candidates"][env_key]
    lcfg = ws.cfg["lean"]
    log_file = ws.logs_dir / f"lean_{env_key}.log"
    rep: dict = {"env_key": env_key, "candidate": cand}
    rep["elan"] = tc.install_elan(ws.cfg["lean_envs"]["elan_installer"], log_file)
    mdir = ws.mathlib_dir(env_key)
    snaps = BuildSnapshots(ws.artifacts, env_key, ws.tmp_dir / "snapshots", log=ws.log)
    rep["drive_builds_before"] = snaps.describe()
    restored = {"restored": None}
    if not (mdir / ".lake").exists():
        restored = snaps.restore(mdir.parent)
        if restored["skipped_invalid"]:
            printer(f"Ignored invalid build artifacts (not reused): {restored['skipped_invalid']}")
    rep["restore"] = restored
    has_final = rep["drive_builds_before"]["final"] != Status.ABSENT.value
    if has_final and restored["restored"] is None and not (mdir / ".lake").exists():
        raise StepError("A finished Mathlib build exists on Drive but could not be restored. Nothing was rebuilt or "
                        f"deleted. Details: {restored['skipped_invalid'] or rep['drive_builds_before']}")
    if not mdir.exists():
        tc.clone_at_commit(cand["repo"], cand["commit"], mdir, log_file)
    prov = _verify_checkout(ws, env_key)
    rep["provenance"] = prov
    if has_final:
        rep["lean_version"] = tc.ensure_toolchain(mdir, cand["expected_toolchain"], log_file)
    if restored.get("final") or (snaps.has_final(deep=False) and (mdir / ".lake").exists()
                                 and _repl_ok(mdir)[0]):
        rep["build_status"] = "complete"
        rep.update(tc.count_build_outputs(mdir))
        if rep["mathlib_oleans"] < rep["mathlib_sources"]:
            raise StepError(f"The restored build is incomplete: {rep['mathlib_oleans']}/{rep['mathlib_sources']} modules.")
        ws.report(f"lean_setup_{env_key}", rep)
        return rep
    if has_final:
        ok, out = _repl_ok(mdir)
        if not ok:
            raise StepError(f"The finished build is present locally, but its REPL does not answer. Nothing was rebuilt.\n{out}")
    if restored["restored"] is None and not (mdir / ".lake" / "build").exists():
        res = tc.run([str(tc.ELAN_BIN / "lake"), "exe", "cache", "get"], cwd=mdir, log_file=log_file,
                     check=False, timeout=3600)
        rep["cache_get_exit"] = res.returncode
        rep["cache_get_tail"] = "\n".join(((res.stdout or "") + (res.stderr or "")).splitlines()[-15:])
        rep["after_cache_get"] = tc.count_build_outputs(mdir)
    before = tc.count_build_outputs(mdir)["mathlib_oleans"]
    t0 = time.monotonic()
    status, info = tc.timed_build(mdir, build_chunk_seconds, log_file, printer=printer,
                                  cpu_limit=lcfg.get("build_cpu_limit"))
    if status == "failed":
        removed = tc.repair_corrupt_outputs(mdir, Path(log_file).read_text(encoding="utf-8", errors="ignore"))
        rep["repaired_outputs"] = removed
        if removed:
            status, info = tc.timed_build(mdir, build_chunk_seconds, log_file, printer=printer,
                                          cpu_limit=lcfg.get("build_cpu_limit"))
    rep["build_info"] = info
    rep["build_seconds_this_session"] = round(time.monotonic() - t0, 1)
    rep.update(tc.count_build_outputs(mdir))
    rep["build_status"] = status
    if status == "failed":
        ws.report(f"lean_setup_{env_key}", rep)
        raise StepError(f"`lake build` failed for {env_key}. {info.get('hint', '')} See {log_file}.")
    meta = {**prov, "mathlib_oleans": rep["mathlib_oleans"], "mathlib_sources": rep["mathlib_sources"]}
    if status == "interrupted":
        last = snaps.latest_snapshot_meta() or {}
        new = rep["mathlib_oleans"] - max(last.get("mathlib_oleans", 0), 0)
        if new >= lcfg.get("snapshot_min_new_oleans", 50) or rep["mathlib_oleans"] > before and not last:
            rep["snapshot"] = snaps.save(mdir, meta, final=False)
        else:
            rep["snapshot"] = {"result": "skipped_no_progress", "new_oleans": new}
        printer(f"Snapshot: {rep['snapshot']}")
        rep["_step_state"] = IN_PROGRESS
        rep["_step_detail"] = f"build interrupted after chunk; oleans {rep['mathlib_oleans']}/{rep['mathlib_sources']}"
        ws.report(f"lean_setup_{env_key}", rep)
        return rep
    ok, out = _repl_ok(mdir)
    rep["repl_ok"], rep["repl_output_tail"] = ok, out
    if not ok:
        ws.report(f"lean_setup_{env_key}", rep)
        raise StepError(f"The REPL did not build or run for {env_key}:\n{out}")
    rep["local_bytes"] = dir_size_bytes(mdir)
    rep["final_archive"] = snaps.save(mdir, {**meta, "build_complete": True}, final=True)
    if rep["final_archive"]["result"] not in ("saved", "already_final"):
        printer(f"WARNING: the completed build could not be saved to Drive: {rep['final_archive']}. "
                "Everything still works in this session, but a new session will have to rebuild.")
    ws.report(f"lean_setup_{env_key}", rep)
    return rep


SMOKE = [
    ("proved", "theorem atp_smoke_ok : (2 : ℕ) + 2 = 4 := by norm_num", "no_errors_no_sorry"),
    ("placeholder", "theorem atp_smoke_sorry : (1 : ℕ) = 1 := by sorry", "sorry_warning"),
    ("false", "theorem atp_smoke_false : (1 : ℕ) = 2 := by norm_num", "error"),
    ("axioms", "theorem atp_smoke_ax : (3 : ℕ) ≤ 5 := by norm_num\n#print axioms atp_smoke_ax", "axioms_info"),
    ("native_decide", "theorem atp_smoke_nd : (7 : ℕ) * 6 = 42 := by native_decide\n#print axioms atp_smoke_nd",
     "axioms_info"),
]


def _open_repl(ws: Workspace, env_key: str) -> LeanRepl:
    lcfg = ws.cfg["lean"]
    return LeanRepl(ws.mathlib_dir(env_key), header=ws.cfg["lean_envs"]["header"],
                    startup_timeout=lcfg["repl_startup_timeout_s"], import_timeout=lcfg["repl_import_timeout_s"])


def step_lean_smoke(ws: Workspace, env_key: str) -> dict:
    _verify_checkout(ws, env_key)
    results = []
    with _open_repl(ws, env_key) as repl:
        startup_s, header_s = repl.startup_seconds, repl.import_seconds
        for label, code, expect in SMOKE:
            t1 = time.monotonic()
            r = repl.check(code, timeout=ws.cfg["lean"]["smoke_case_timeout_s"])
            ok = {"no_errors_no_sorry": not r.errors and not r.has_sorry_warning and not r.timeout,
                  "sorry_warning": r.has_sorry_warning and not r.errors,
                  "error": bool(r.errors),
                  "axioms_info": any("axioms" in m.data or "depends on" in m.data for m in r.messages)}[expect]
            results.append({"case": label, "expect": expect, "ok": ok, "seconds": round(time.monotonic() - t1, 2),
                            "messages": [{"severity": m.severity, "data": m.data[:400]} for m in r.messages]})
    rep = {"env_key": env_key, "repl_startup_seconds": startup_s, "header_import_seconds": header_s, "cases": results,
           "all_ok": all(c["ok"] for c in results)}
    ws.report(f"lean_smoke_{env_key}", rep)
    if not rep["all_ok"]:
        raise StepError(f"Lean smoke tests failed for {env_key}; see reports/lean_smoke_{env_key}.json. "
                        "The compilation audit is blocked until this is fixed.")
    return rep


# ===================================================================== acquisition & parsing
def step_acquire(ws: Workspace) -> dict:
    rep = sources.acquire(ws.cfg["datasets"]["sources"], ws.datasets_dir / "raw", ws.datasets_dir / "sources_lock.json")
    ws.report("dataset_acquisition", rep)
    return rep


def load_problems(ws: Workspace) -> list[loaders.Problem]:
    raw = ws.datasets_dir / "raw"
    header = ws.cfg["lean_envs"]["header"]
    try:
        mf = loaders.load_minif2f_deepseek(raw / "minif2f_deepseek" / "minif2f.jsonl")
        split_map = loaders.parse_putnam_split(raw / "putnam_split" / "putnam_rewrite_solved_train_test_split.txt")
        pb = loaders.load_putnam_rewrite(raw / "putnam_rewrite" / "putnam_rewrite_solved.jsonl", split_map, header)
    except (loaders.ParseError, FileNotFoundError) as exc:
        raise StepError(f"Dataset files are missing or malformed: {exc}. Re-run Section 9 (acquisition); "
                        "a checksum mismatch against the lock file is reported there.") from exc
    return mf + pb


def dataset_fingerprint(ws: Workspace, problems=None) -> dict:
    problems = problems if problems is not None else load_problems(ws)
    lock = ws.datasets_dir / "sources_lock.json"
    return {"sources_lock_sha256": sha256_file(lock) if lock.exists() else None,
            "statements": statements_fingerprint(problems)}


def step_parse_and_compare(ws: Workspace, with_numina: bool = True) -> dict:
    problems = load_problems(ws)
    mismatch = [p.problem_id for p in problems if p.header != ws.cfg["lean_envs"]["header"]]
    if mismatch:
        raise StepError(f"{len(mismatch)} records carry a header different from configs/lean_envs.yaml "
                        f"(first: {mismatch[:5]}). The shared-header assumption does not hold.")
    counts: dict = {}
    for p in problems:
        counts.setdefault(p.dataset, {}).setdefault(p.source_split, 0)
        counts[p.dataset][p.source_split] += 1
    mf_test = [p for p in problems if p.dataset == "minif2f" and p.source_split == "test"]
    goedel = loaders.load_minif2f_goedel(ws.datasets_dir / "raw" / "minif2f_goedel" / "minif2f.jsonl")
    rep = {"counts": counts, "n_total": len(problems), "dataset_fingerprint": dataset_fingerprint(ws, problems),
           "goedel_cross_check": corrections.compare_copies(mf_test, goedel, "goedel")}
    if with_numina:
        nsrc = ws.cfg["datasets"]["sources"]["minif2f_numina"]
        try:
            numina = corrections.load_numina_test(ws.tmp_dir / "hf", nsrc["revision"])
            rep["numina_corrections"] = {**corrections.compare_copies(mf_test, numina, "numina"),
                                         "revision": nsrc["revision"]}
        except Exception as exc:  # noqa: BLE001 - optional source; reported, then handled in the review
            rep["numina_corrections"] = {"error": f"{type(exc).__name__}: {exc}", "revision": nsrc["revision"]}
    else:
        rep["numina_corrections"] = {"skipped": True}
    ws.report("dataset_parse_and_compare", rep)
    return rep


# ===================================================================== compilation audit
def audit_provenance(ws: Workspace, env_key: str) -> dict:
    return {"lean": lean_env_provenance(ws.cfg, env_key), "timeout_s": ws.cfg["lean"]["statement_timeout_s"],
            "max_attempts": ws.cfg["selection"]["audit_max_attempts"],
            "code": code_hash("lean/messages.py", "datasets/audit.py", "datasets/loaders.py")}


def audit_id(ws: Workspace, env_key: str) -> str:
    return f"{env_key}_{fingerprint(audit_provenance(ws, env_key))[:12]}"


def audit_checkpoint(ws: Workspace, env_key: str) -> JsonlCheckpoint:
    return JsonlCheckpoint(ws.datasets_dir / "audit" / f"audit_{audit_id(ws, env_key)}.jsonl", key_field="key")


def step_audit(ws: Workspace, env_key: str, progress_every: int = 25, checker=None) -> dict:
    """`checker` is only for CPU dry runs (mock REPL); normally the real Lean REPL of the verified checkout."""
    problems = load_problems(ws)
    ck = audit_checkpoint(ws, env_key)
    aid = audit_id(ws, env_key)

    def progress(i, n):
        if i % progress_every == 0 or i == n:
            ws.log.info("audit %s: %d/%d", env_key, i, n)

    kw = dict(timeout=ws.cfg["lean"]["statement_timeout_s"], max_attempts=ws.cfg["selection"]["audit_max_attempts"],
              progress=progress)
    if checker is not None:
        recs = audit_mod.audit_statements(problems, checker, ck, aid, **kw)
    else:
        _verify_checkout(ws, env_key)
        with _open_repl(ws, env_key) as repl:
            recs = audit_mod.audit_statements(problems, repl, ck, aid, **kw)
    if len(recs) != len(problems):
        raise StepError(f"Audit incomplete: {len(recs)}/{len(problems)} current records.")
    rep = {"env_key": env_key, "audit_id": aid, "provenance": audit_provenance(ws, env_key),
           "dataset_fingerprint": dataset_fingerprint(ws, problems), "n_records": len(recs),
           "summary": audit_mod.summarize_audit(recs),
           "rule_exclusions": audit_mod.rule_exclusions(recs), "review_items": audit_mod.review_items(recs),
           "checkpoint_sha256": sha256_file(ck.log.path),
           "note": "ELABORATES_WITH_PLACEHOLDER = statement compatibility only; no theorem has been proved."}
    ws.report(f"audit_{env_key}", rep)
    return rep


# ===================================================================== duplicates & splits
def _labels(problems):
    return {p.problem_id: f"{p.dataset}:{'dev' if p.source_split in ('valid', 'train') else 'test'}" for p in problems}


def step_duplicates(ws: Workspace) -> dict:
    problems = load_problems(ws)
    lab = _labels(problems)
    rep = dedup.find_duplicates([(p.problem_id, lab[p.problem_id], p.formal_statement) for p in problems],
                                threshold=ws.cfg["leakage"]["near_duplicate_jaccard"])
    rep["dataset_fingerprint"] = dataset_fingerprint(ws, problems)
    ws.report("duplicates", rep)
    return rep


def _check_fp(ws: Workspace, rep: dict, name: str, problems) -> None:
    if rep.get("dataset_fingerprint") != dataset_fingerprint(ws, problems):
        raise StepError(f"reports/{name}.json was produced from different dataset inputs. Re-run that section.")


def _rule_based_exclusions(ws: Workspace, env_key: str, problems) -> tuple[set, dict, list]:
    aud = ws.read_report(f"audit_{env_key}")
    _check_fp(ws, aud, f"audit_{env_key}", problems)
    if aud["audit_id"] != audit_id(ws, env_key):
        raise StepError("The audit report belongs to a different audit configuration; re-run Section 10.")
    recs = audit_mod.current_records(audit_checkpoint(ws, env_key), aud["audit_id"], problems)
    if len(recs) != len(problems):
        raise StepError("Audit records do not cover every current statement; re-run Section 10.")
    eligible = audit_mod.eligible_ids(recs)
    excluded = dict(audit_mod.rule_exclusions(recs))                       # R1
    dups = ws.read_report("duplicates")
    _check_fp(ws, dups, "duplicates", problems)
    lab = _labels(problems)
    for group in dups["exact_cross_partition"]:                          # R2
        for pid in group:
            if lab[pid].endswith(":test"):
                excluded.setdefault(pid, "exact_duplicate_of_dev_statement")
    sup = supplementary_result(ws, env_key)
    if sup:                                                               # approved 2026-12-13, see PROTOCOL_DEVIATIONS
        for pid in sup["recovered"]:
            eligible.add(pid)
            excluded.pop(pid, None)
        for pid, why in sup["additional_exclusions"].items():             # R3
            excluded.setdefault(pid, why)
    return eligible, excluded, audit_mod.review_items(recs)


# ===================================================================== problem-specific headers (PD-02)
def putnam_headers() -> dict:
    return read_json(REPO_ROOT / "configs" / "putnam_headers.json")


def supplementary_id(ws: Workspace, env_key: str) -> str:
    return fingerprint({"lean": lean_env_provenance(ws.cfg, env_key), "audit": audit_id(ws, env_key),
                        "headers": sha256_file(REPO_ROOT / "configs" / "putnam_headers.json"),
                        "decisions": sha256_file(REPO_ROOT / "configs" / "review_decisions.json"),
                        "code": code_hash("stage2_final.py")})[:12]


def supplementary_result(ws: Workspace, env_key: str) -> dict | None:
    """Result of the supplementary audit if it belongs to the current inputs, else None."""
    p = ws.reports_dir / f"supplementary_audit_{env_key}.json"
    rep = read_json(p) if p.exists() else None
    return rep if rep and rep.get("supplementary_id") == supplementary_id(ws, env_key) else None


def with_final_headers(problems, recovered) -> list:
    """Replace the header of recovered Putnam problems; theorem statements are never touched."""
    import dataclasses
    ov = putnam_headers()["overrides"]
    out = []
    for p in problems:
        if p.problem_id in recovered:
            base = p.header[:p.header.index("open ")]
            p = dataclasses.replace(p, header=f"{base}{ov[p.name]['open']}\n\n", header_origin="official_putnambench_open")
        out.append(p)
    return out


def step_provisional_splits(ws: Workspace, env_key: str) -> dict:
    """Deterministic PROVISIONAL sampling (rule-based exclusions only). Never frozen here."""
    problems = load_problems(ws)
    eligible, excluded, audit_review = _rule_based_exclusions(ws, env_key, problems)
    pending = {it["problem_id"] for it in audit_review}
    res = splits.build_splits(problems, eligible - pending, excluded, ws.cfg["selection"])
    res.update({"status": "PROVISIONAL", "env_key": env_key, "excluded": excluded,
                "provisionally_withheld_pending_review": sorted(pending),
                "supplementary_id": (supplementary_result(ws, env_key) or {}).get("supplementary_id"),
                "dataset_fingerprint": dataset_fingerprint(ws, problems),
                "config_hash_selection": config_hash(ws.cfg["selection"])})
    ws.report("splits_provisional", res)
    return res


# ===================================================================== declaration extraction & index
def decls_provenance(ws: Workspace, env_key: str) -> dict:
    return {"lean": lean_env_provenance(ws.cfg, env_key),
            "extractor_sha256": sha256_file(REPO_ROOT / "lean" / "Extract.lean.template")}


def decls_name(ws: Workspace, env_key: str) -> str:
    return artifact_name("mathlib_decls", env_key, decls_provenance(ws, env_key))


def render_extractor(template: Path, decls_out: Path, modules_out: Path, dest: Path, limit: int = 0) -> Path:
    text = template.read_text(encoding="utf-8")
    text = text.replace("__DECLS__", str(decls_out)).replace("__MODULES__", str(modules_out)) \
        .replace("__LIMIT__", str(int(limit)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    return dest


# Declarations whose module is known from the pinned sources; a wrong module index cannot go unnoticed.
EXTRACT_PROBES = {"Nat.add_comm": "Init.Data.Nat.Basic", "Nat.Prime": "Mathlib.Data.Nat.Prime",
                  "Finset.sum_range_succ": "Mathlib.Algebra.BigOperators.Group.Finset",
                  "Real.sqrt_lt_sqrt": "Mathlib.Data.Real.Sqrt"}
MAX_PP_ERROR_FRACTION = 0.05


def validate_extraction(decls: Path, mods: Path, lean_out: str) -> dict:
    """Check the extractor's output; raises StepError. Returns statistics."""
    m = re.search(r"\[atp_extract\] done: written=(\d+) pp_errors=(\d+) no_module=(\d+) processed=(\d+) loop_ms=(\d+)",
                  lean_out)
    total = re.search(r"\[atp_extract\] constants in environment: (\d+)", lean_out)
    if not m or not total:
        raise StepError("Extraction output has no completion line.")
    written, pp_errors, no_module, processed, loop_ms = map(int, m.groups())
    modules = set(mods.read_text(encoding="utf-8").split("\n")) - {""}
    n, bad, found = 0, [], {}
    for rec in corpus_mod.read_decls(decls):
        n += 1
        if rec.get("module") not in modules or not rec.get("name") or not rec.get("kind") or not rec.get("type") \
                or rec["type"].startswith("failed to pretty print"):
            bad.append(rec.get("name"))
        if rec.get("name") in EXTRACT_PROBES:
            found[rec["name"]] = rec
    problems = []
    if n != written or n == 0:
        problems.append(f"{n} records on disk, {written} reported by Lean")
    if bad:
        problems.append(f"{len(bad)} invalid records, e.g. {bad[:5]}")
    if pp_errors > MAX_PP_ERROR_FRACTION * max(n, 1):
        problems.append(f"{pp_errors}/{n} types could not be pretty-printed")
    for name, mod in EXTRACT_PROBES.items():
        got = found.get(name)
        if got is None or got["module"] != mod or got["type"] == "<pp-error>":
            problems.append(f"known declaration {name}: expected module {mod}, got {got}")
    if problems:
        raise StepError("Extraction output is invalid: " + "; ".join(problems))
    return {"n_declarations": n, "pp_errors": pp_errors, "no_module": no_module, "processed": processed,
            "constants_in_environment": int(total.group(1)), "loop_seconds": loop_ms / 1000,
            "n_modules": len(modules), "probes": found}


def _run_extractor(ws: Workspace, env_key: str, work: Path, limit: int, timeout_s: int) -> tuple[Path, Path, str, dict]:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    decls, mods = work / "decls.jsonl", work / "modules.txt"
    lean_file = render_extractor(REPO_ROOT / "lean" / "Extract.lean.template", decls, mods, work / "AtpExtract.lean",
                                 limit)
    log_file = ws.logs_dir / f"extract_{env_key}.log"
    res = tc.run([str(tc.ELAN_BIN / "lake"), "env", "lean", str(lean_file)], cwd=ws.mathlib_dir(env_key),
                 log_file=log_file, timeout=timeout_s, check=False)
    out = (res.stdout or "") + (res.stderr or "")
    tail = "\n".join(out.splitlines()[-60:])
    if res.returncode != 0 or not decls.exists() or "[atp_extract] done" not in out:
        hint = " The process was killed, probably out of memory." if res.returncode in (-9, 137) else ""
        raise StepError(f"Declaration extraction failed (exit {res.returncode}).{hint} BM25 indexing is blocked.\n"
                        f"Lean output tail (full log: {log_file}):\n{tail}")
    try:
        stats = validate_extraction(decls, mods, out)
    except StepError as exc:
        raise StepError(f"{exc}\nLean output tail (full log: {log_file}):\n{tail}") from exc
    return decls, mods, out, stats


def step_extract_test(ws: Workspace, env_key: str, limit: int = 5000, timeout_s: int = 1800) -> dict:
    """Compile the extractor with the real Lean and extract a small sample. Writes no artifact."""
    _verify_checkout(ws, env_key)
    work = ws.tmp_dir / "extract_test"
    t0 = time.monotonic()
    _decls, _mods, _out, stats = _run_extractor(ws, env_key, work, limit, timeout_s)
    secs = round(time.monotonic() - t0, 1)
    full_loop = stats["loop_seconds"] * stats["constants_in_environment"] / max(stats["processed"], 1)
    rep = {"env_key": env_key, "limit": limit, "seconds": secs, **stats,
           "estimated_full_minutes": round((secs - stats["loop_seconds"] + full_loop) / 60, 1),
           "extractor_sha256": sha256_file(REPO_ROOT / "lean" / "Extract.lean.template")}
    ws.report(f"extract_test_{env_key}", rep)
    shutil.rmtree(work, ignore_errors=True)
    return rep


def step_extract(ws: Workspace, env_key: str, timeout_s: int = 4 * 3600) -> dict:
    prov = decls_provenance(ws, env_key)
    name = decls_name(ws, env_key)
    man = ws.reuse(name, prov)
    if man:
        return man
    _verify_checkout(ws, env_key)
    work = ws.tmp_dir / "extract" / name
    t0 = time.monotonic()
    decls, mods, out, stats = _run_extractor(ws, env_key, work, 0, timeout_s)
    secs = round(time.monotonic() - t0, 1)
    d = ws.artifacts.begin(name)
    with open(decls, "rb") as src, gzip.open(d / "decls.jsonl.gz", "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst)
    shutil.copy2(mods, d / "modules.txt")
    man = ws.artifacts.commit(name, metadata={"provenance": prov, "n_declarations": stats["n_declarations"],
                                              "seconds": secs, "statistics": stats,
                                              "lean_stdout_tail": out.splitlines()[-5:]})
    shutil.rmtree(work, ignore_errors=True)
    ws.report(f"extract_{env_key}", man)
    return man


def _decls_path(ws: Workspace, name: str) -> Path:
    """Decompressed copy of a specific declarations artifact, verified against its manifest checksum."""
    gz = ws.artifacts.path(name) / "decls.jsonl.gz"
    if ws.artifacts.status(name, deep=False) != Status.COMPLETE:
        raise StepError(f"Declarations artifact {name} is not COMPLETE; run Section 12 first.")
    expected = ws.artifacts.manifest(name)["files"]["decls.jsonl.gz"]["sha256"]
    out = ws.tmp_dir / "extract" / name / "decls_from_artifact.jsonl"
    marker = out.with_suffix(".source_sha256")
    if out.exists() and marker.exists() and marker.read_text().strip() == expected:
        return out
    if sha256_file(gz) != expected:
        raise StepError(f"Declarations archive of {name} fails its checksum; delete the artifact and re-run Section 12.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(gz, "rb") as src, open(out, "wb") as dst:
        shutil.copyfileobj(src, dst)
    marker.write_text(expected)
    return out


def index_provenance(ws: Workspace, env_key: str, problems) -> dict:
    return {"decls_artifact": decls_name(ws, env_key), "retrieval": ws.cfg["retrieval"],
            "benchmark_names": fingerprint(sorted(p.name.lower() for p in problems)),
            "code": code_hash("retrieval/bm25.py", "retrieval/corpus.py")}


def index_name(ws: Workspace, env_key: str, problems) -> str:
    return artifact_name("bm25", env_key, index_provenance(ws, env_key, problems))


def step_index(ws: Workspace, env_key: str) -> dict:
    problems = load_problems(ws)
    prov = index_provenance(ws, env_key, problems)
    name = index_name(ws, env_key, problems)
    man = ws.reuse(name, prov)
    if man:
        return man
    dname = prov["decls_artifact"]
    if ws.artifacts.status(dname, deep=True) != Status.COMPLETE:
        raise StepError(f"Declarations artifact {dname} is missing or invalid; BM25 indexing is blocked. Run Section 12.")
    rcfg = ws.cfg["retrieval"]
    bench = {p.name.lower() for p in problems}
    work = ws.tmp_dir / "retrieval" / name
    work.mkdir(parents=True, exist_ok=True)
    corpus_path = work / "corpus.jsonl"
    stats = corpus_mod.build_corpus(_decls_path(ws, dname), corpus_path, rcfg, bench)

    def docs():
        for rec in corpus_mod.read_decls(corpus_path):
            yield rec["name"], document_tokens(rec, rcfg["name_weight"], rcfg["include_docstrings"])

    # Build, fingerprint, save and release; then reload and rebuild sequentially (one index in memory at a time).
    idx = BM25Index.build(docs(), rcfg["bm25_k1"], rcfg["bm25_b"])
    fp1, n_docs, vocab, avgdl = idx.fingerprint(), idx.n_docs, len(idx.postings), idx.avgdl
    probe = ["Nat.Prime", "Finset.sum_range_succ", "abs_sub_lt_iff", "Real.sqrt_lt_sqrt"]
    probe_res = {q: [n for n, _ in idx.search(tokenize(q), 5)] for q in probe}
    d = ws.artifacts.begin(name)
    idx.save(d / "bm25_index.json.gz")
    del idx
    reloaded = BM25Index.load(d / "bm25_index.json.gz")
    reload_ok = reloaded.fingerprint() == fp1 and probe_res == {q: [n for n, _ in reloaded.search(tokenize(q), 5)]
                                                               for q in probe}
    del reloaded
    rebuild_ok = BM25Index.build(docs(), rcfg["bm25_k1"], rcfg["bm25_b"]).fingerprint() == fp1
    with open(corpus_path, "rb") as src, gzip.open(d / "corpus.jsonl.gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    meta = {"provenance": prov, "corpus": stats, "n_docs": n_docs, "vocab": vocab, "avgdl": avgdl,
            "fingerprint": fp1, "rebuild_identical": rebuild_ok, "reload_identical": reload_ok,
            "probe_queries": probe_res}
    if not (rebuild_ok and reload_ok):
        ws.artifacts.invalidate(name)
        raise StepError("BM25 index is not deterministic/reloadable; the artifact was discarded.")
    man = ws.artifacts.commit(name, metadata=meta)
    shutil.rmtree(work, ignore_errors=True)
    ws.report(f"bm25_{env_key}", man)
    return man


# ===================================================================== leakage
def step_leakage(ws: Workspace, env_key: str, exact_probe: bool = False, probe_limit: int | None = None) -> dict:
    problems = load_problems(ws)
    names = [p.name for p in problems]
    dname, iname = decls_name(ws, env_key), index_name(ws, env_key, problems)
    for n in (dname, iname):
        if ws.artifacts.status(n, deep=True) != Status.COMPLETE:
            raise StepError(f"Artifact {n} is missing or invalid; leakage checks are blocked (Sections 12-13).")
    lcfg = ws.cfg["leakage"]
    mods = (ws.artifacts.path(dname) / "modules.txt").read_text(encoding="utf-8").split()
    rep: dict = {"env_key": env_key, "decls_artifact": dname, "index_artifact": iname,
                 "dataset_fingerprint": dataset_fingerprint(ws, problems)}
    rep["L0_imported_source_scan"] = leakage.scan_imported_sources(ws.mathlib_dir(env_key), names, mods)
    rep["L1_import_accessibility"] = leakage.accessibility_check(mods, ["Archive", "Counterexamples"])
    rep["L2_archive_overlap"] = leakage.archive_overlap(ws.mathlib_dir(env_key), names)
    dpath = _decls_path(ws, dname)
    rep["L3_name_matches_full_environment"] = leakage.name_matches(
        [d["name"] for d in corpus_mod.read_decls(dpath)], names)
    types = {}

    def full_docs():
        for d in corpus_mod.read_decls(dpath):
            if d.get("type") != "<pp-error>":
                types[d["name"]] = d.get("type", "")
                yield d["name"], document_tokens(d, 1, False)

    full_idx = BM25Index.build(full_docs())
    stmts = {p.problem_id: dedup.normalize_statement(loaders.strip_header(p.formal_statement)) for p in problems}
    rep["L4_statement_similarity_flags"] = leakage.statement_similarity_flags(
        full_idx, types, stmts, k=lcfg["bm25_candidates_per_statement"], threshold=lcfg["corpus_similarity_flag"])
    del full_idx, types
    with gzip.open(ws.artifacts.path(iname) / "corpus.jsonl.gz", "rt", encoding="utf-8") as fh:
        corpus_names = {json.loads(line)["name"] for line in fh if line.strip()}
    rep["flagged_in_retrieval_corpus"] = sorted({f["declaration"] for f in rep["L4_statement_similarity_flags"]}
                                                & corpus_names)
    if exact_probe:
        rep["L5_exact_probe"] = _exact_probe(ws, env_key, problems, lcfg["exact_probe"]["timeout_s"], probe_limit)
    ws.report(f"leakage_{env_key}", rep)
    if not rep["L1_import_accessibility"]["ok"]:
        raise StepError("L1 failed: Archive/Counterexamples or benchmark-like modules are importable by proofs. "
                        "Split freezing is blocked; see reports/leakage_<env>.json.")
    return rep


def _exact_probe(ws: Workspace, env_key: str, problems, timeout: float, limit: int | None) -> dict:
    pid = f"{env_key}_{fingerprint(lean_env_provenance(ws.cfg, env_key))[:12]}"
    ckpt = JsonlCheckpoint(ws.datasets_dir / "audit" / f"exact_probe_{pid}.jsonl", key_field="key")
    recs = ckpt.records()
    todo = [p for p in problems if recs.get(f"{pid}::{p.problem_id}", {}).get("statement_sha256") != p.statement_sha256]
    if limit is not None:
        todo = todo[:limit]
    with _open_repl(ws, env_key) as repl:
        for i, p in enumerate(todo, 1):
            r = repl.check(p.formal_statement.rstrip() + "\n  exact?", timeout=timeout)
            ckpt.add(f"{pid}::{p.problem_id}", problem_id=p.problem_id, statement_sha256=p.statement_sha256,
                     timeout=r.timeout, closed_by=parse_exact_probe(r))
            if i % 25 == 0:
                ws.log.info("exact? probe %d/%d", i, len(todo))
    recs = ckpt.records()
    hits = [r for r in recs.values() if r.get("closed_by")]
    return {"n_probed": len(recs), "n_closed_by_single_library_term": len(hits),
            "hits": [{"problem_id": r["problem_id"], "term": r["closed_by"]} for r in hits],
            "n_timeouts": sum(1 for r in recs.values() if r.get("timeout"))}


# ===================================================================== review & final freeze
def build_review(ws: Workspace, env_key: str) -> dict:
    problems = load_problems(ws)
    sup = supplementary_result(ws, env_key)
    prov_split = ws.read_report("splits_provisional")
    _check_fp(ws, prov_split, "splits_provisional", problems)
    if prov_split.get("supplementary_id") != (sup or {}).get("supplementary_id"):
        raise StepError("The provisional splits predate the supplementary audit; run that step again.")
    lk = ws.read_report(f"leakage_{env_key}")
    _check_fp(ws, lk, f"leakage_{env_key}", problems)
    if lk["decls_artifact"] != decls_name(ws, env_key) or lk["index_artifact"] != index_name(ws, env_key, problems):
        raise StepError("The leakage report refers to other declaration/index artifacts; re-run Section 14.")
    if not lk["L1_import_accessibility"]["ok"]:
        raise StepError("L1 failed; freezing is blocked.")
    _eligible, _excluded, audit_review = _rule_based_exclusions(ws, env_key, problems)
    cmp = ws.read_report("dataset_parse_and_compare")
    _check_fp(ws, cmp, "dataset_parse_and_compare", problems)
    dups = ws.read_report("duplicates")
    items = []
    for it in audit_review:                                                # P2
        items.append({"id": f"P2:{it['problem_id']}", "problem_id": it["problem_id"], "kind": "audit_unresolved",
                      "evidence": it, "proposed": "exclude"})
    numina = cmp.get("numina_corrections", {})
    if "error" in numina:
        items.append({"id": "P1:numina_unavailable", "problem_id": None, "kind": "corrections_source_unavailable",
                      "evidence": numina, "proposed": "keep"})
    for d in numina.get("differing", []):                                  # P1
        if d["kind"] == "substantive_candidate":
            items.append({"id": f"P1:minif2f/{d['name']}", "problem_id": f"minif2f/{d['name']}",
                          "kind": "published_correction_substantive", "evidence": d["diff"][:3000],
                          "proposed": "exclude"})
    for p in dups["near_cross_partition"]:                                 # P3
        items.append({"id": f"P3-near:{p['a']}|{p['b']}", "problem_id": p["b"] if "test" in p["partition_b"] else p["a"],
                      "kind": "near_duplicate_cross_partition", "evidence": p, "proposed": "keep"})
    for h in lk["L0_imported_source_scan"]["hits"]:
        for b in h["benchmarks"]:
            pid = next((p.problem_id for p in problems if p.name == b), None)
            items.append({"id": f"P3-L0:{h['module']}:{b}", "problem_id": pid, "kind": "benchmark_name_in_imported_source",
                          "evidence": h, "proposed": "exclude"})
    for m in lk["L3_name_matches_full_environment"]:
        for b in m["benchmarks"]:
            pid = next((p.problem_id for p in problems if p.name == b), None)
            items.append({"id": f"P3-L3:{m['declaration']}:{b}", "problem_id": pid,
                          "kind": "benchmark_named_declaration_in_environment", "evidence": m, "proposed": "exclude"})
    for f in lk["L4_statement_similarity_flags"]:
        items.append({"id": f"P3-L4:{f['problem_id']}:{f['declaration']}", "problem_id": f["problem_id"],
                      "kind": "similar_library_statement", "evidence": f, "proposed": "keep"})
    for h in lk.get("L5_exact_probe", {}).get("hits", []):
        items.append({"id": f"P3-L5:{h['problem_id']}", "problem_id": h["problem_id"],
                      "kind": "closed_by_single_library_term", "evidence": h, "proposed": "keep"})
    items.sort(key=lambda x: x["id"])
    review = {"env_key": env_key, "provisional_fingerprint": prov_split["fingerprint"],
              "dataset_fingerprint": dataset_fingerprint(ws, problems), "items": items,
              "shortfalls_provisional": prov_split["shortfalls"],
              "supplementary_id": (sup or {}).get("supplementary_id")}
    review["review_fingerprint"] = fingerprint({k: review[k] for k in ("env_key", "provisional_fingerprint",
                                                                       "dataset_fingerprint", "items")})
    return review


def _write_review_files(ws: Workspace, review: dict) -> None:
    ws.report("split_review", review)
    template = {"review_fingerprint": review["review_fingerprint"], "approved_by": "", "date": "",
                "decisions": {it["id"]: "PENDING" for it in review["items"]},
                "allowed_values": ["exclude", "keep"],
                "proposed": {it["id"]: it["proposed"] for it in review["items"]}}
    atomic_write_json(ws.review_dir / "split_decisions_TEMPLATE.json", template)
    lines = ["# Split review (generated)", "",
             f"Review fingerprint: `{review['review_fingerprint']}`", "",
             "Each item needs a decision `exclude` or `keep`. Decisions must not depend on model performance.",
             "Copy split_decisions_TEMPLATE.json to split_decisions.json in this folder and fill in the decisions,",
             "or send the results bundle and the decisions will be prepared with you.",
             "P2 items (unresolved audit) cannot be `keep`: either `exclude`, or raise the timeout and re-run the audit.",
             "",
             f"Provisional shortfalls: {review['shortfalls_provisional'] or 'none'}", "",
             "| id | kind | problem | proposed |", "|---|---|---|---|"]
    lines += [f"| {it['id']} | {it['kind']} | {it['problem_id']} | {it['proposed']} |" for it in review["items"]]
    atomic_write_text(ws.review_dir / "split_review.md", "\n".join(lines) + "\n")


def step_review_and_freeze(ws: Workspace, env_key: str) -> dict:
    problems = load_problems(ws)
    review = build_review(ws, env_key)
    _write_review_files(ws, review)
    decisions = {}
    if review["items"]:
        dpath = ws.review_dir / "split_decisions.json"
        if not dpath.exists():
            return {"_step_state": PENDING_REVIEW, "_step_detail": f"{len(review['items'])} review items; "
                    "decisions file review/split_decisions.json missing", "n_items": len(review["items"])}
        dec = read_json(dpath)
        if dec.get("review_fingerprint") != review["review_fingerprint"]:
            raise StepError("review/split_decisions.json belongs to a different review (fingerprint mismatch). "
                            "Regenerate decisions from the current split_decisions_TEMPLATE.json.")
        decisions = dec.get("decisions", {})
        bad = {k: v for k, v in decisions.items() if v not in ("exclude", "keep")}
        missing = [it["id"] for it in review["items"] if it["id"] not in decisions]
        if bad or missing:
            return {"_step_state": PENDING_REVIEW, "_step_detail": f"undecided items: {len(bad) + len(missing)}",
                    "undecided": sorted(list(bad) + missing)}
    eligible, excluded, _ = _rule_based_exclusions(ws, env_key, problems)
    keep_unresolved = [it["id"] for it in review["items"]
                       if it["kind"] == "audit_unresolved" and decisions.get(it["id"]) == "keep"]
    if keep_unresolved:
        raise StepError(f"'keep' is not possible for unresolved audit items {keep_unresolved}: these statements were "
                        "never shown to elaborate. Either decide 'exclude', or raise lean.statement_timeout_s and "
                        "re-run the audit (Section 10).")
    for it in review["items"]:
        if decisions.get(it["id"]) == "exclude" and it["problem_id"]:
            excluded.setdefault(it["problem_id"], f"approved_review:{it['kind']}")
    sup = supplementary_result(ws, env_key)
    problems = with_final_headers(problems, set((sup or {}).get("recovered", [])))
    res = splits.build_splits(problems, eligible, excluded, ws.cfg["selection"])
    res.update({"supplementary_id": (sup or {}).get("supplementary_id"),
                "header_overrides": {p.problem_id: p.header for p in problems
                                     if p.header_origin == "official_putnambench_open"},
                "status": "FROZEN", "env_key": env_key, "excluded": excluded,
                "review_fingerprint": review["review_fingerprint"], "decisions": decisions,
                "dataset_fingerprint": dataset_fingerprint(ws, problems),
                "config_hash_selection": config_hash(ws.cfg["selection"]),
                "scope_note": ws.cfg["datasets"]["selection_scope_note"]})
    name = "splits_frozen"
    st = ws.artifacts.status(name, deep=True)
    if st == Status.CORRUPT:
        raise StepError("The frozen split artifact on Drive is CORRUPT. It is a scientific record and is not "
                        "regenerated automatically; report this before continuing.")
    if st == Status.COMPLETE:
        frozen = read_json(ws.artifacts.path(name) / "split_manifest.json")
        same = frozen["fingerprint"] == res["fingerprint"]
        ws.report("splits_recheck", {"frozen": frozen["fingerprint"], "recomputed": res["fingerprint"], "identical": same})
        if not same:
            raise StepError("Frozen splits already exist with different content; refusing to overwrite. "
                            "Inputs or decisions changed after freezing (see reports/splits_recheck.json).")
        return {**frozen, "_step_detail": "already frozen; recomputation identical"}
    d = ws.artifacts.begin(name)
    by_id = {p.problem_id: p for p in problems}
    for part in ("dev", "pilot", "test"):
        with open(d / f"{part}.jsonl", "w", encoding="utf-8") as fh:
            for pid in res[part]:
                fh.write(json.dumps(by_id[pid].to_dict(), ensure_ascii=False) + "\n")
    atomic_write_json(d / "split_manifest.json", res)
    ws.artifacts.commit(name, metadata={"fingerprint": res["fingerprint"], "env_key": env_key})
    ws.report("splits_frozen", res)
    return res


# ===================================================================== tests, final report, bundle
def step_cpu_tests(ws: Workspace) -> dict:
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=REPO_ROOT,
                       capture_output=True, text=True,
                       env={**{k: v for k, v in os.environ.items() if not k.startswith("ATP_")},   # never the real folders
                            "PYTHONPATH": str(REPO_ROOT / "src")})
    tail = r.stderr.strip().splitlines()[-3:]
    rep = {"returncode": r.returncode, "summary": tail, "output_tail": r.stderr[-6000:]}
    ws.report("cpu_tests", rep)
    if r.returncode != 0:
        raise StepError(f"CPU tests FAILED (return code {r.returncode}): {tail}")
    return rep


def step_final_report(ws: Workspace) -> dict:
    usage = ws.artifacts.usage_bytes()
    steps = ws.status.steps()
    final = {"generated_utc": _dt.datetime.utcnow().isoformat() + "Z", "config_hash": ws.cfg.hash(),
             "package_fingerprint": ws.package_fp, "overall_status": ws.status.overall(),
             "steps": {k: {"state": v["state"], "detail": (v.get("detail") or "")[:500]} for k, v in steps.items()},
             "artifacts": {k: v.value for k, v in ws.artifacts.list().items()},
             "artifact_bytes_human": {k: human_bytes(v) for k, v in usage.items()},
             "drive_project_bytes": dir_size_bytes(ws.cfg.drive_root),
             "reports_present": sorted(p.stem for p in ws.reports_dir.glob("*.json"))}
    ws.report("stage2_final_report", final)
    return final


def make_bundle(ws: Workspace) -> Path:
    """Diagnostic results bundle; its file name and README carry the overall status (possibly incomplete)."""
    overall = ws.status.overall()
    tag = overall.replace(" ", "_")
    out = ws.cfg.drive_root / f"stage2_results_bundle_{tag}.zip"
    d = ws.cfg.drive_root
    paths = list((d / "reports").glob("*.json")) + list((d / "logs").glob("*.log")) + list((d / "review").glob("*")) \
        + list((d / "datasets" / "audit").glob("*.jsonl")) + [d / "datasets" / "sources_lock.json"] \
        + list((d / "artifacts" / "splits_frozen").glob("*"))
    tmp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("BUNDLE_STATUS.txt", f"overall_status: {overall}\npackage_fingerprint: {ws.package_fp}\n"
                   f"complete: {overall == 'VALIDATED'}\ncreated_utc: {_dt.datetime.utcnow().isoformat()}Z\n")
        for p in paths:
            if p.exists() and p.is_file() and p.stat().st_size < 50 * 2**20:
                z.write(p, p.relative_to(d).as_posix())
    os.replace(tmp, out)
    return out
