"""Measurements and projections from stored records. Every number is computed from executed runs."""
from __future__ import annotations

import datetime as _dt
import json
import os
import statistics as st
import threading
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from ..integrity import atomic_write_json, atomic_write_text, read_json
from ..model.backends import gpu_info
from .calibrate import PRIOR, calibrate
from .runner import Lab, PartStoreLog, final_scope, latest, load_experiment, select_test


class GpuMonitor:
    """Samples GPU memory and utilisation every 10 s while active; also keeps the peak."""

    def __init__(self):
        self.peak = 0
        self._stop = threading.Event()

    def __enter__(self):
        def loop():
            while not self._stop.is_set():
                g = gpu_info()
                if g:
                    self.peak = max(self.peak, g["memory_used_mib"])
                self._stop.wait(10)
        threading.Thread(target=loop, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()


def pct(x: list, q: float):
    s = sorted(x)
    return s[min(len(s) - 1, int(q * len(s)))] if s else None


def summary(x: list) -> dict:
    return {"n": len(x), "mean": round(st.fmean(x), 1), "p50": pct(x, .5), "p90": pct(x, .9), "max": max(x)} if x else {"n": 0}


def system_table(rows: list[dict]) -> dict:
    out = {}
    for s in sorted({r["system"] for r in rows}):
        R = [r for r in rows if r["system"] == s]
        H = [h for r in R for h in r["history"]]
        n_ok = sum(r["solved"] for r in R)
        tok = sum(r["tokens_out"] for r in R)
        acts = defaultdict(lambda: [0, 0, 0])
        for h in H:
            acts[h["action"]][0] += 1
            acts[h["action"]][1] += h["success"]
            acts[h["action"]][2] += h["tokens_out"]
        out[s] = {"episodes": len(R), "solved": n_ok, "solve_rate": round(n_ok / len(R), 4),
                  "by_dataset": {d: f"{sum(r['solved'] for r in R if r['dataset'] == d)}/{sum(r['dataset'] == d for r in R)}"
                                 for d in sorted({r["dataset"] for r in R})},
                  "solved_by_first_attempt": sum(r["initial_solved"] for r in R),
                  "mean_tokens_per_episode": round(tok / len(R), 1), "tokens_per_solved": round(tok / n_ok, 1) if n_ok else None,
                  "mean_input_tokens": round(sum(r["tokens_in"] for r in R) / len(R), 1),
                  "mean_wall_seconds": round(st.fmean(r["wall_seconds"] for r in R), 1),
                  "mean_lean_seconds": round(st.fmean(r["lean_seconds"] for r in R), 1),
                  "stop_reasons": dict(Counter(r["stop"] for r in R)),
                  "actions": {a: {"n": v[0], "solved": v[1], "mean_tokens": round(v[2] / v[0], 1)} for a, v in sorted(acts.items())},
                  "error_categories": dict(Counter(h["category_after"] for h in H if h["category_after"]).most_common())}
    return out


def call_stats(rows: list[dict]) -> dict:
    by = defaultdict(dict)
    for r in rows:
        for h in r["history"]:
            for c in h["detail"].get("calls", []):
                by[c["kind"]][c["key"], c["grant"]] = c
    out = {}
    for k, v in sorted(by.items()):
        c = list(v.values())
        out[k] = {"distinct_calls": len(c), "output_tokens": summary([x["out"] for x in c]),
                  "input_tokens": summary([x["in"] for x in c]), "truncated": round(sum(x["finish"] == "length" for x in c) / len(c), 4)}
    return out


def pilot_report(lab: Lab, pilot: dict, hardware: dict | None = None) -> dict:
    """Evaluate the pilot, write the frozen-calibration candidate and project the runtime of both scopes."""
    exp = pilot.get("experiment") or load_experiment("pilot")
    cal, B = pilot["calibration"], exp["budget"]
    keys = {**{s: lab.run_key(s, PRIOR) for s in ("B1", "B2", "EXPLORE")}, **{s: lab.run_key(s, cal) for s in ("B3", "M1")}}
    rows = latest(lab.results("pilot"), keys, B)
    from .store import PartStore
    pool_rows = PartStore(lab.root / "pilot" / "pools").read()
    pool_rows = list({(r["tag"], r["problem"], r["seed"], r["i"]): r for r in pool_rows}.values())
    if pool_rows:
        tag = pool_rows[-1]["tag"]
        pool_rows = [r for r in pool_rows if r["tag"] == tag]
    by = defaultdict(list)
    for r in pool_rows:
        by[r["problem"]].append(r)
    final_cal = calibrate(rows, [v for v in by.values()], B, lab.cfg["common"]["hot_start"], lab.cfg["common"]["max_breakdowns"])
    # Frozen: the calibration that B3 and M1 really used in the pilot. `final_cal` has the same attempts in another order plus the
    # breakdowns of B3/M1; it shows how well the data determine lambda and was never evaluated, so it is reported only.
    atomic_write_json(lab.root / "calibration_frozen.json", cal)
    sessions = [s for s in PartStoreLog(lab.root / "pilot" / "sessions.jsonl").read() if s.get("new_tokens", 0) > 20000
                and s["backend"] == lab.gen.desc]
    new, sec = sum(s["new_tokens"] for s in sessions), sum(s["wall_seconds"] for s in sessions)
    tps = new / sec if sec else None
    table = system_table(rows)
    lens = [r["tokens"] for r in pool_rows]
    cap = lab.cfg["common"]["caps"]["RETRY"]
    pool = {"attempts": len(pool_rows), "proofs": sum(r["ok"] for r in pool_rows), "output_tokens": summary(lens),
            "truncated_at_cap": round(sum(r["finish"] == "length" for r in pool_rows) / max(1, len(pool_rows)), 4), "cap": cap,
            "finished_within": {str(b): round(sum(r["finish"] == "stop" and r["tokens"] <= b for r in pool_rows) / max(1, len(pool_rows)), 4)
                                for b in (4096, 8192, 12288, 16384)},
            "problems_solved_by_any_attempt": sum(any(r["ok"] for r in v) for v in by.values()), "problems": len(by),
            "statement_rewritten_by_model": sum(bool(r["rewritten"]) for r in pool_rows),
            "lean_t1_seconds": summary([r["t1"] for r in pool_rows]), "lean_t2_seconds": summary([r["t2"] for r in pool_rows if r["t2"]])}

    def project(scope: str) -> dict:
        sc, out = final_scope(scope), {}
        n = len(select_test(lab, sc["main"]))
        m1 = table.get("M1", {}).get("mean_tokens_per_episode")
        tot = 0.0
        for part in ("main", "ablation"):
            e = sc[part]
            t = sum(table.get(s, {}).get("mean_tokens_per_episode") or m1 or B for s in e["systems"]) * n * len(e["seeds"])
            t *= e["budget"] / B
            tot += t
            out[part] = {"episodes": n * len(e["seeds"]) * len(e["systems"]), "tokens": int(t),
                         "gpu_hours_upper": round(t / tps / 3600, 1) if tps else None}
        out["total_gpu_hours_upper"] = round(tot / tps / 3600, 1) if tps else None
        if scope == "t4":
            out["total_by_test_problems"] = {str(k): round(tot / n * k / tps / 3600, 1) for k in (30, 60, 100, 143)} if tps else None
        return out

    rep = {"created_utc": _dt.datetime.utcnow().isoformat() + "Z", "scope": "development problems only; not test results",
           "hardware": hardware or lab.hardware, "backend": lab.gen.desc, "budget": B, "experiment": exp, "systems": table, "calls": call_stats(rows),
           "attempt_pools": pool, "throughput": {"new_tokens": new, "wall_seconds": round(sec, 1),
                                                 "aggregate_tokens_per_second": round(tps, 1) if tps else None, "sessions": len(sessions)},
           "infra_failures": sum(r["status"] == "FAILED_INFRA" for r in lab.results("pilot")),
           "verifier_infra_failures": sum(r["verifier_infra_failures"] for r in rows),
           "sketches": dict(Counter(h["detail"]["sketch"].split(":")[0] if h["detail"]["sketch"] else "?" for r in rows
                                    for h in r["history"] if "sketch" in h["detail"])),
           "retrieval": {"uses": sum(h["action"] == "RETRIEVE" for r in rows for h in r["history"]),
                         "lemma_used_in_code": sum(bool(h["detail"].get("used")) for r in rows for h in r["history"])},
           "calibration_frozen": cal, "recalibration_for_comparison": final_cal, "projection": {s: project(s) for s in (("t4",) if exp.get("agent_common") else ("preferred", "deadline_safe"))},
           "projection_note": "Upper estimate: assumes no sharing of identical calls between systems, the pilot's mean tokens per "
                              "episode and the same GPU and software. Test problems may need more tokens than pilot problems."}
    d = lab.root / "pilot"
    atomic_write_json(d / "pilot_report.json", rep)
    atomic_write_text(d / "pilot_report.md", to_markdown(rep))
    proofs = [{"problem_id": r["problem_id"], "system": r["system"], "code": r["final_code"]} for r in rows if r["solved"]]
    atomic_write_json(d / "accepted_proofs.json", {"note": "for the manual soundness audit", "proofs": proofs})
    return rep


def to_markdown(rep: dict) -> str:
    L = ["# Pilot report (development problems only)", "", f"GPU: {rep['hardware']}", f"Backend: {rep['backend']}", "",
         "| System | Solved | miniF2F | PutnamBench | Mean tokens | Tokens / solved | Wall s |", "|---|---|---|---|---|---|---|"]
    for s, t in rep["systems"].items():
        L.append(f"| {s} | {t['solved']}/{t['episodes']} | {t['by_dataset'].get('minif2f')} | {t['by_dataset'].get('putnambench')} "
                 f"| {t['mean_tokens_per_episode']} | {t['tokens_per_solved']} | {t['mean_wall_seconds']} |")
    p = rep["attempt_pools"]
    L += ["", f"Whole-proof attempts: {p['proofs']}/{p['attempts']} verified; output tokens {p['output_tokens']}; truncated at "
          f"{p['cap']}: {p['truncated_at_cap']:.1%}; finished within: {p['finished_within']}",
          f"Throughput: {rep['throughput']}", f"Sketches: {rep['sketches']}", "", "## Projected runtime"]
    for s, v in rep["projection"].items():
        L.append(f"- {s}: {v}")
    return "\n".join(L + ["", rep["projection_note"], ""])


def make_bundle(lab_root: Path, drive_root: Path, name: str, extra: list[Path] = ()) -> Path:
    """Results bundle without the (large) raw model outputs of the call cache."""
    out = drive_root / f"{name}.zip"
    tmp = out.with_suffix(".zip.tmp")
    files = [p for p in Path(lab_root).rglob("*") if p.is_file() and "call_cache" not in p.parts and not p.name.startswith("tmp-")]
    files += [p for p in extra if Path(p).exists()]
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            try:
                arc = p.relative_to(drive_root).as_posix()
            except ValueError:
                arc = f"local/{p.name}"
            if p.stat().st_size < 80 * 2**20:
                z.write(p, arc)
    os.replace(tmp, out)
    return out


__all__ = ["GpuMonitor", "call_stats", "json", "make_bundle", "pilot_report", "read_json", "system_table"]
