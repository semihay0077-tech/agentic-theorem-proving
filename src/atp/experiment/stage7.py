"""One resumable sequence for the approved scope: remaining check -> pilot replay from saved calls -> freeze -> main -> ablations."""
from __future__ import annotations

import shutil

from .. import pipeline as pl
from ..integrity import atomic_write_json, read_json
from . import analysis, report
from . import integration as it
from . import runner as R

SCOPE, MAX_HOURS = "intermediate", 14.0
STATEMENT = f"I approve the {SCOPE} scope after evaluating the pilot"


def projection(lab: R.Lab) -> dict:
    """Upper: every method pays for all its tokens. Expected: identical calls are generated once, as measured in the pilot."""
    cal, scope = read_json(lab.root / "calibration_frozen.json"), R.final_scope(SCOPE)
    keys = {**{s: lab.run_key(s, R.PRIOR) for s in ("B1", "B2")}, **{s: lab.run_key(s, cal) for s in ("B3", "M1")}}
    rows = R.latest(lab.results("pilot"), keys, scope["main"]["budget"])
    tps = read_json(lab.root / "pilot" / "pilot_report.json")["throughput"]["aggregate_tokens_per_second"]
    up = phys = 0.0
    for ds, n in scope["main"]["test_problems"].items():
        sub = [r for r in rows if r["dataset"] == ds]
        m = max(1, len({r["problem_id"] for r in sub}))
        per = {s: sum(r["tokens_out"] for r in sub if r["system"] == s) / m for s in keys}
        up += n * (sum(per.values()) + len(scope["ablation"]["systems"]) * per["M1"])
        uniq = {(c["key"], c["grant"]): c["out"] for r in sub for h in r["history"] for c in h["detail"]["calls"]}
        phys += n * sum(uniq.values()) / m
    return {"tokens_per_second": tps, "main_and_ablation_hours_upper": round(up / tps / 3600, 1),
            "main_hours_expected_with_sharing": round(phys / tps / 3600, 1)}


def freeze(lab: R.Lab, conc: int, printer) -> None:
    """Development data only: diagnosis of saved traces, replay of the pilot with the final code, projection, approval."""
    analysis.development_diagnosis(lab, printer)
    now = lab.root / "pilot" / "pilot_report.json"
    first = now.with_name("pilot_report_original.json")
    if now.exists() and not first.exists():
        shutil.copyfile(now, first)
    n0 = lab.gen.new_tokens
    pilot = R.run_pilot(lab, conc, R.load_experiment("pilot"), printer)      # saved calls are reused
    if not pilot["complete"]:
        raise RuntimeError("The pilot replay is not complete. Run the cell again.")
    new = lab.gen.new_tokens - n0
    rep = report.pilot_report(lab, pilot, lab.hardware)
    if first.exists():                                                       # throughput of the real pilot, not of the replay
        rep["throughput"] = read_json(first)["throughput"]
        atomic_write_json(now, rep)
    printer(f"[2/5] Pilot replayed with {new:,} new tokens: "
            + ", ".join(f"{s} {t['solved']}/{t['episodes']}" for s, t in rep["systems"].items())
            + f"; B3 lambda {pilot['calibration']['b3_lambda']:g}; sketches {rep['sketches']}")
    pr = projection(lab)
    printer(f"      Projected runtime: {pr}")
    if pr["main_and_ablation_hours_upper"] > MAX_HOURS:
        raise pl.StepError("The projected runtime is much higher than expected; the main experiment was not started.")
    R.record_approval(lab, SCOPE, STATEMENT)
    printer("[2/5] Configuration frozen and approval saved on Drive")


def run(ws, lab: R.Lab, extra_seeds: list[int] | None = None, printer=print) -> dict:
    conc = lab.hardware["profile"]["concurrency"]
    if lab.hardware["profile"]["precision"] != "bf16":
        raise pl.StepError("This scope was approved for an A100 with BF16. The present GPU uses another precision.")

    # 1. only the check whose code changed is repeated
    suite = it.Suite(lab.root, printer)
    if "lean.decomposition" in suite.missing(it.LEAN_CHECKS):
        suite.check("lean.decomposition", lambda: it.decomposition_check(lab.verifier, ws.cfg["lean_envs"]["header"]))
    bad = suite.missing(it.LEAN_CHECKS)
    if bad:
        report.make_bundle(lab.root, ws.cfg.drive_root, "stage3_5_results_bundle")
        raise pl.StepError(f"Lean checks not passed: {bad}. Nothing was started; send stage3_5_results_bundle.zip.")
    printer("[1/5] Real Lean checks are valid for this package")

    # 2. freeze
    if R.approval_path(lab).exists():
        R.check_approval(lab, read_json(lab.root / "calibration_frozen.json"))
        printer("[2/5] Approved configuration found on Drive and unchanged")
    else:
        freeze(lab, conc, printer)

    # 3.-5. test problems
    def block(mode, systems, seeds=None):
        for _ in range(2):                                                   # the second pass repeats infrastructure failures only
            r = R.run_test_mode(lab, mode, conc, None, printer, systems, seeds)
            if not r["failed_infra"]:
                break
        if not r["complete"] or r["failed_infra"]:
            raise RuntimeError("This block is not complete. Run the cell again; finished episodes are kept.")

    def publish(seeds=None):
        out = analysis.analyse(lab, SCOPE, seeds, printer)
        printer(report.make_bundle(lab.root, ws.cfg.drive_root, "final_results_bundle",
                                   [ws.reports_dir / "splits_frozen.json", R.approval_path(lab)]))
        return out

    sc = R.final_scope(SCOPE)
    printer("[3/5] MAIN: B1, B2, B3, M1 on the frozen test problems, seed 101")
    block("main", sc["main"]["systems"])
    publish()
    first, *rest = sc["ablation"]["systems"]
    printer(f"[4/5] ABLATION: {first}")
    block("ablation", [first])
    publish()
    printer(f"[5/5] ABLATION: {rest}")
    block("ablation", rest)
    out = publish()
    done = list(sc["main"]["seeds"])
    for sd in [s for s in sc["extension_seeds"] if s in (extra_seeds or [])]:
        printer(f"[extension] seed {sd}")
        block("main", sc["main"]["systems"], [sd])
        block("ablation", sc["ablation"]["systems"], [sd])
        done.append(sd)
        out = publish(done)
    printer("FINISHED. Send final_results_bundle.zip.")
    return out
