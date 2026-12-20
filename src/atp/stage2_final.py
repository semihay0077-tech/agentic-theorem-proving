"""Stage 2 finalization (approved 2026-12-13): supplementary audit, review decisions, freeze.

Nothing is rebuilt. Earlier audit records are never written to. All existing freeze prerequisites stay in force and the
supplementary audit is an additional mandatory step.
"""
from __future__ import annotations

import datetime as _dt
import re
import shutil

from . import pipeline as pl
from .eventlog import JsonlCheckpoint
from .integrity import atomic_write_json, read_json, sha256_bytes, sha256_file
from .lean.messages import AuditStatus, classify_statement_audit
from .status import OK

HOTFIX1_FP = "c63d25b4205957e2b7779e28328c4ad6af69da43b665019b74ab9b138e1a6e67"
HOTFIX2_FP = "9ab1a4d3d8bfba6db5be3fa93d6acbe862d17bbb0122340ba4d94f7cf533b9b3"
EXPECTED_AUDIT_ID = "E1_d027cfc14edc"
# Steps whose code and inputs are unchanged since Hotfix 2 (provisional_splits, freeze_splits, cpu_tests are re-run).
CARRY = ("environment", "lean_setup", "lean_smoke", "acquire", "parse_compare", "audit", "duplicates", "extract",
         "index", "leakage")


RERUN = ("lean_setup", "lean_smoke")        # executed for real in every finalization, so an earlier failure is harmless


def carry_over(ws, env_key: str = "E1", rerun: tuple = ()) -> list[str]:
    """Rebind finished Hotfix 2 step records to this package, after checking that their results are still the same.

    Records that a previous version of this package had already taken over keep their origin and are accepted again."""
    if pl.audit_id(ws, env_key) != EXPECTED_AUDIT_ID:
        raise pl.StepError("The audit configuration differs from the executed one; nothing was carried over.")
    problems = pl.load_problems(ws)
    for n in (pl.decls_name(ws, env_key), pl.index_name(ws, env_key, problems)):
        if ws.artifacts.status(n, deep=True).value != "COMPLETE":
            raise pl.StepError(f"Artifact {n} is not COMPLETE on Drive; nothing was carried over.")
    data = ws.status._load()
    moved = []
    for s in CARRY:
        r = data["steps"].get(s)
        if r and r["state"] == OK and r["package_fp"] != ws.package_fp \
                and r.get("carried_over_from", r["package_fp"]) in (HOTFIX2_FP, HOTFIX1_FP):
            data["steps"][s] = {**r, "package_fp": ws.package_fp, "carried_over_from": HOTFIX2_FP}
            moved.append(s)
    if moved:
        data["overall"] = ws.status.overall(data["steps"])
        atomic_write_json(ws.status.path, data)
    missing = [s for s in CARRY if ws.status.get(s) != OK and s not in rerun]
    if missing:
        raise pl.StepError(f"Stage 2 steps not finished on this Drive: {missing}. Run notebook 01 first.")
    return moved


def repair_local_sources(ws, env_key: str) -> list[str]:
    """Until this package, CPU tests started from the notebook could write two placeholder files into the LOCAL checkout
    (never to Drive, and after the leakage scan). Compiled files were not touched. Restore the two sources from git."""
    import subprocess
    mdir, fixed = ws.mathlib_dir(env_key), []
    for rel, fake in (("Mathlib/Order/Basic.lean", "theorem Nat.succ_le_iff : True := trivial"),
                      ("Archive/Imo/Imo1964Q1.lean", "-- solution")):
        f = mdir / rel
        if f.exists() and f.read_text(encoding="utf-8", errors="replace").strip() == fake:
            subprocess.run(["git", "checkout", "--", rel], cwd=mdir, check=True, capture_output=True)
            fixed.append(rel)
    return fixed


def _constants_cmd(name: str) -> str:
    return (f"\nrun_cmd Lean.Elab.Command.liftTermElabM do\n  let c ← Lean.getConstInfo `{name}\n"
            '  Lean.logInfo m!"[atp-const] {c.type.getUsedConstants.toList}"\n')


def _same_type_cmd(a: str, b: str) -> str:
    return (f"\nrun_cmd Lean.Elab.Command.liftTermElabM do\n  let a ← Lean.getConstInfo `{a}\n"
            f"  let b ← Lean.getConstInfo `{b}\n"
            "  let same ← if a.type == b.type then pure true else Lean.Meta.isDefEq a.type b.type\n"
            '  Lean.logInfo m!"[atp-same] {same}"\n')


def _rename(stmt: str, name: str, new: str) -> str:
    out, n = re.subn(r"(\btheorem\s+)" + re.escape(name) + r"(?![\w'])", lambda m: m.group(1) + new, stmt, count=1)
    assert n == 1, name
    return out


def _tag(resp, tag: str) -> str | None:
    for m in resp.messages:
        if m.data.startswith(f"[{tag}]"):
            return m.data[len(tag) + 2:].strip()
    return None


def step_supplementary_audit(ws, env_key: str, checker=None) -> dict:
    """Real-Lean checks: (A) no statement depends on an auto-bound identifier, (B) recovered Putnam headers elaborate and
    use the intended constants, (C) authorised vs official-header types of all Putnam statements, (D) equivalence claims."""
    from .lean.pool import HeaderRepl
    problems = pl.load_problems(ws)
    by_id = {p.problem_id: p for p in problems}
    hdr = pl.putnam_headers()
    dec = read_json(pl.REPO_ROOT / "configs" / "review_decisions.json")
    sid = pl.supplementary_id(ws, env_key)
    main_audit = pl.audit_checkpoint(ws, env_key).log.path
    sha_before = sha256_file(main_audit)
    ck = JsonlCheckpoint(ws.datasets_dir / "audit" / f"supplementary_{env_key}_{sid}.jsonl")
    lcfg = ws.cfg["lean"]
    own = checker is None
    if own:
        pl._verify_checkout(ws, env_key)
        checker = HeaderRepl(ws.mathlib_dir(env_key), recycle_after=400, startup_timeout=lcfg["repl_startup_timeout_s"],
                             import_timeout=lcfg["repl_import_timeout_s"])
    T = lcfg["statement_timeout_s"]
    targets = {f"putnambench/{n}" for n in hdr["overrides"]}
    final = {p.problem_id: p for p in pl.with_final_headers(problems, targets)}
    recovered, extra, notes = [], {}, {"auto_bound": {}, "type_comparison": {}, "equivalence": {}}

    def errs(r):
        return [m.data[:600] for m in r.errors][:5] or ([r.failure] if r.failure else []) or (["timeout"] if r.timeout else [])

    try:
        # B: recovered headers
        for pid in sorted(targets):
            p, ov = final[pid], hdr["overrides"][by_id[pid].name]
            r = checker.check("set_option autoImplicit false in\n" + p.audit_code() + _constants_cmd(p.name), T, p.header)
            used = set(re.findall(r"[^\s,`\[\]]+", _tag(r, "atp-const") or ""))
            status = classify_statement_audit(r)
            missing = [c for c in ov["required_constants"] if c not in used]
            bad = [c for c in ov["forbidden_constants"] if c in used]
            good = status == AuditStatus.ELABORATES_WITH_PLACEHOLDER and not missing and not bad
            ck.add(f"B::{pid}", check="recovered_header", problem_id=pid, statement_sha256=p.statement_sha256, header=p.header,
                   status=status.value, missing_constants=missing, forbidden_found=bad, used_constants=sorted(used),
                   errors=errs(r), recovered=good)
            if good:
                recovered.append(pid)
            else:
                extra[pid] = "problem_specific_header_not_validated"
        # A: auto-bound identifiers, with the final header of every problem
        for p in problems:
            q = final[p.problem_id] if p.problem_id in recovered else p
            if p.problem_id in targets and p.problem_id not in recovered:
                continue
            r = checker.check("set_option autoImplicit false in\n" + q.audit_code(), T, q.header)
            if r.timeout or r.failure:
                r = checker.check("set_option autoImplicit false in\n" + q.audit_code(), 3 * T, q.header)
            if classify_statement_audit(r) != AuditStatus.ELABORATES_WITH_PLACEHOLDER:
                notes["auto_bound"][p.problem_id] = errs(r)
                extra[p.problem_id] = "statement_depends_on_auto_bound_identifier"
                ck.add(f"A::{p.problem_id}", check="auto_bound", problem_id=p.problem_id, errors=errs(r),
                       statement_sha256=p.statement_sha256)
        # C: informative comparison of the two headers for every Putnam statement
        for p in problems:
            if p.dataset != "putnambench":
                continue
            auth = (final[p.problem_id] if p.problem_id in recovered else p).header
            op = auth[auth.index("open "):].strip()
            off = hdr["official_open"][p.name]
            a, b = _rename(p.audit_code(), p.name, "atp_cmp_a"), _rename(p.audit_code(), p.name, "atp_cmp_b")
            code = f"section\n{op}\n{a}\nend\nsection\n{off}\n{b}\nend\n" + _same_type_cmd("atp_cmp_a", "atp_cmp_b")
            r = checker.check(code, T)
            notes["type_comparison"][p.problem_id] = {"true": "identical", "false": "DIFFERENT"}.get(
                _tag(r, "atp-same"), "not_comparable: " + "; ".join(e[:120] for e in errs(r)))
        # D: equivalence claims behind `keep` decisions
        for iid, d in dec["items"].items():
            if d.get("lean_equivalence_check"):
                r = checker.check(d["lean_equivalence_check"], T, ws.cfg["lean_envs"]["header"])
                notes["equivalence"][iid] = not (r.errors or r.timeout or r.failure or r.has_sorry_warning)
                ck.add(f"D::{iid}", check="equivalence", ok=notes["equivalence"][iid], errors=errs(r))
    finally:
        if own:
            checker.close()
    if sha256_file(main_audit) != sha_before:
        raise pl.StepError("The original audit file changed during the supplementary audit.")
    rep = {"supplementary_id": sid, "env_key": env_key, "original_audit_id": pl.audit_id(ws, env_key),
           "original_audit_sha256": sha_before, "recovered": sorted(recovered), "additional_exclusions": extra, **notes,
           "checkpoint": ck.log.path.name, "utc": _dt.datetime.utcnow().isoformat() + "Z",
           "note": "Placeholders test statements only; no theorem has been proved."}
    ws.report(f"supplementary_audit_{env_key}", rep)
    return rep


def write_decisions(ws, env_key: str) -> dict:
    """Write review/split_decisions.json from the reviewed decisions; refuses if any item or its evidence changed."""
    sup = pl.supplementary_result(ws, env_key)
    if sup is None:
        raise pl.StepError("Run the supplementary audit first.")
    review = pl.build_review(ws, env_key)
    dec = read_json(pl.REPO_ROOT / "configs" / "review_decisions.json")
    items = {it["id"]: it for it in review["items"]}
    if set(items) != set(dec["items"]):
        raise pl.StepError(f"Review items differ from the reviewed ones: {sorted(set(items) ^ set(dec['items']))}")
    out, reasons = {}, {}
    for iid, d in dec["items"].items():
        if sha256_bytes(items[iid]["evidence"].encode("utf-8")) != d["evidence_sha256"]:
            raise pl.StepError(f"The evidence of {iid} changed since it was reviewed.")
        out[iid], reasons[iid] = d["decision"], d["reason"]
        if d["decision"] == "keep" and not sup["equivalence"].get(iid, False):
            out[iid], reasons[iid] = "exclude", "Equivalence could not be confirmed in Lean: " + d["reason"]
    doc = {"review_fingerprint": review["review_fingerprint"], "approved_by": "project owner (policy of 2026-12-13)",
           "date": "2026-12-13", "decisions": out, "reasons": reasons, "policy": dec["policy"]}
    path = ws.review_dir / "split_decisions.json"
    if path.exists() and read_json(path) != doc:
        shutil.copy2(path, path.with_name(f"split_decisions_previous_{sha256_file(path)[:8]}.json"))
    atomic_write_json(path, doc)
    return doc


def finalize(ws, env_key: str = "E1", checker=None, setup=None, run_tests: bool = True,
             accept_exclusions: bool = False) -> dict:
    """The single Stage 2 finalization entry point. Safe to repeat.

    If the supplementary audit excludes a statement that was not already excluded in the review, nothing is frozen until
    `accept_exclusions=True` is passed, so that a technical problem cannot silently shrink the test set."""
    S, real = ws.status, checker is None and setup is None
    print("[1/6] Carried over finished steps:", ", ".join(carry_over(ws, env_key, RERUN if real else ())) or "already done")
    if real:
        r = S.run("lean_setup", lambda: pl.step_lean_setup(ws, env_key), requires=("environment",))
        if fixed := repair_local_sources(ws, env_key):
            print("        restored local source files:", fixed)
        sm = S.run("lean_smoke", lambda: pl.step_lean_smoke(ws, env_key), requires=("lean_setup",))
        print(f"[2/6] Lean ready: {r['build_status']}, {r.get('mathlib_oleans')}/{r.get('mathlib_sources')} modules; "
              f"smoke tests {sum(c['ok'] for c in sm['cases'])}/{len(sm['cases'])}")
    sup = pl.supplementary_result(ws, env_key) if S.get("supplementary_audit") == OK else None
    sup = sup or S.run("supplementary_audit", lambda: step_supplementary_audit(ws, env_key, checker),
                       requires=("lean_smoke", "audit", "leakage"))
    print(f"[3/6] Supplementary audit {sup['supplementary_id']}: recovered {len(sup['recovered'])} Putnam statements")
    for pid, why in sorted(sup["additional_exclusions"].items()):
        print("        excluded:", pid, "-", why)
    diff = {k: v for k, v in sup["type_comparison"].items() if v != "identical"}
    print(f"        Putnam types equal under the official header: {len(sup['type_comparison']) - len(diff)}"
          f"/{len(sup['type_comparison'])}")
    for k, v in diff.items():
        print("         ", k, "->", v[:200])
    dec_items = read_json(pl.REPO_ROOT / "configs" / "review_decisions.json")["items"]
    reviewed = {k.split(":", 1)[1] for k, d in dec_items.items() if d["decision"] == "exclude"}
    unexpected = sorted(set(sup["additional_exclusions"]) - reviewed)
    if unexpected and not accept_exclusions:
        raise pl.StepError(f"Nothing was frozen. Statements would be excluded unexpectedly: {unexpected}. Details: "
                           f"reports/supplementary_audit_{env_key}.json. Send that file, or pass accept_exclusions=True.")
    old = ws.reports_dir / "splits_provisional.json"
    keep = ws.reports_dir / "splits_provisional_before_recovery.json"
    if old.exists() and not keep.exists():
        shutil.copy2(old, keep)
    S.run("provisional_splits", lambda: pl.step_provisional_splits(ws, env_key), requires=("audit", "duplicates",
                                                                                         "supplementary_audit"))
    dec = write_decisions(ws, env_key)
    v = list(dec["decisions"].values())
    print(f"[4/6] Review decisions written: {v.count('keep')} keep, {v.count('exclude')} exclude")
    fz = S.run("freeze_splits", lambda: pl.step_review_and_freeze(ws, env_key), requires=("provisional_splits", "leakage"))
    if fz.get("_step_state"):
        raise pl.StepError(f"Splits were not frozen: {fz}")
    n = lambda part, ds: sum(x.startswith(ds) for x in fz[part])  # noqa: E731
    print("[5/6] FROZEN:", {part: {ds: n(part, ds) for ds in ("minif2f", "putnambench")} for part in ("dev", "pilot", "test")},
          "| shortfalls:", fz["shortfalls"] or "none", "| fingerprint", fz["fingerprint"][:16])
    if run_tests:
        print("[6/6] CPU tests:", S.run("cpu_tests", lambda: pl.step_cpu_tests(ws))["summary"])
    fin = pl.step_final_report(ws)
    print("STAGE 2 STATUS:", fin["overall_status"], "| bundle:", pl.make_bundle(ws).name)
    return fz


def load_split(ws, part: str) -> list[dict]:
    """Records of a frozen split (checksums verified)."""
    from .artifacts import Status
    if ws.artifacts.status("splits_frozen", deep=True) != Status.COMPLETE:
        raise pl.StepError("The final splits are not frozen yet. Finish the Stage 2 finalization first.")
    import json
    with open(ws.artifacts.path("splits_frozen") / f"{part}.jsonl", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]
