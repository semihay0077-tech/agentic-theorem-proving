"""Stage 8C runs: the frozen systems on the newly added problems, three seeds, fixed block order, separate storage."""
from __future__ import annotations

import datetime as _dt
import re
import threading
import time
from collections import Counter
from pathlib import Path

from .. import pipeline as pl
from ..integrity import atomic_write_json, read_json
from . import multiseed, report
from . import runner as R
from . import stage8c_data as D
from . import stage8c_stats as S

SCOPE, SEEDS, BUDGET = "intermediate", [101, 202, 303], 32768
MAIN, FIRST, REST = ["B1", "B2", "B3", "M1"], ["M1_no_cost"], ["M1_no_repair", "M1_no_retrieve", "M1_no_error_features"]
BLOCKS = [("main", MAIN, "minif2f"), ("main", MAIN, "proofnet"), ("main", MAIN, "matholympiad"), ("ablation", FIRST, None),
          ("ablation", REST, None)]
SCHEDULE = [(m, s, ds, sd) for m, s, ds in BLOCKS for sd in SEEDS]        # fixed before any Stage 8C output exists
TPS = 600.0                                                              # Stage 8B, A100 40 GB (main blocks)


def lab8c(ws, lab: R.Lab) -> R.Lab:
    """Same backend, verifier and retriever; own result and call-cache folders."""
    x = R.Lab(ws, lab.gen.backend, lab.verifier, lab.retriever, lab.hardware, root=D.root(ws) / "experiments")
    x.base_cfg = x.cfg = lab.base_cfg
    x.problems = lab.problems                                   # frozen Stage 2 splits (used only for the seed check)
    return x


def unit_problems(man: dict, dataset: str | None) -> dict:
    return {r["problem_id"]: r for r in man["problems"] if dataset in (None, r["dataset"])}


def protect_8b(ws, lab: R.Lab) -> str:
    """Fingerprint of all Stage 8B episodes; recorded once, checked before and after every block."""
    rows, recs, modes = multiseed.load(lab, SCOPE)
    full = all(len(rows[s].get(sd, {})) == len(recs) for s in modes for sd in SEEDS)
    if not full:
        raise pl.StepError("Stage 8B is not complete for this configuration. Nothing was started.")
    dig = "".join(multiseed.digest(rows, sd) for sd in SEEDS)
    p = D.root(ws) / "stage8b_fingerprint.json"
    if not p.exists():
        atomic_write_json(p, {"digest": dig, "episodes": len(recs) * len(modes) * len(SEEDS), "utc": _dt.datetime.utcnow().isoformat() + "Z"})
    elif read_json(p)["digest"] != dig:
        raise pl.StepError("The Stage 8B results differ from those recorded when Stage 8C started. Nothing was started.")
    return dig


class Progress:
    def __init__(self, lab: R.Lab, cal: dict, man: dict, printer, est: dict):
        self.lab, self.cal, self.man, self.printer, self.est, self.lock = lab, cal, man, printer, est, threading.Lock()

    def start(self, k: int) -> int:
        self.k, (self.mode, self.systems, self.ds, self.seed) = k, SCHEDULE[k]
        self.recs = unit_problems(self.man, self.ds)
        keys = {s: self.lab.run_key(s, self.cal) for s in self.systems}
        self.count = Counter(r["system"] for r in R.latest(self.lab.results(self.mode), keys, BUDGET, set(self.recs)) if r["seed"] == self.seed)
        self.t0, self.n0 = time.monotonic(), self.lab.gen.new_tokens
        return len(self.recs) * len(self.systems) - sum(self.count.values())

    def add(self, system: str) -> None:
        with self.lock:
            self.count[system] += 1

    def hours_left(self) -> tuple[float, float]:
        total = len(self.recs) * len(self.systems)
        part, dt, new = sum(self.count.values()) / max(1, total), time.monotonic() - self.t0, self.lab.gen.new_tokens - self.n0
        tps = new / dt if dt > 900 and new > 2e5 else TPS
        this = self.est["unit_tokens"][str(self.k)] * (1 - part) / tps / 3600
        later = sum(self.est["unit_tokens"][str(j)] for j in range(self.k + 1, len(SCHEDULE))) / tps / 3600
        return this, this + later

    def __call__(self, msg) -> None:
        self.printer(msg)
        if re.match(r"\[\w+\] \d+/\d+ episodes", str(msg)):
            with self.lock:
                c = dict(self.count)
            a, b = self.hours_left()
            n = len(self.recs)
            self.printer(f"      {self.ds or 'all new'} seed {self.seed} | " + ", ".join(f"{s} {c.get(s, 0)}/{n}" for s in self.systems)
                         + f" | remaining {n * len(self.systems) - sum(c.values())} | about {a:.1f} h left in this block, {b:.1f} h for the "
                           "rest of the plan (estimate)")


def estimate(lab: R.Lab, man: dict) -> dict:
    """Physical tokens per problem and seed, measured in Stage 8B (miniF2F; PutnamBench for the other benchmarks)."""
    rows, _, modes = multiseed.load(lab, SCOPE)
    per: dict = {}
    for ds in ("minif2f", "putnambench"):
        mains, abls = [], []
        for sd in SEEDS:
            for p in {p for s in rows for p, r in rows[s].get(sd, {}).items() if r["dataset"] == ds}:
                a = {(c["key"], c["grant"]): c["out"] for s in MAIN for c in multiseed._calls(rows[s][sd][p])}
                b = {(c["key"], c["grant"]): c["out"] for s in modes if modes[s] == "ablation" for c in multiseed._calls(rows[s][sd][p])}
                mains.append(sum(a.values()))
                abls.append(sum(o for k, o in b.items() if k not in a))
        per[ds] = {"main": sum(mains) / len(mains), "ablation": sum(abls) / len(abls)}
    like = {"minif2f": "minif2f", "proofnet": "putnambench", "matholympiad": "putnambench"}
    n = Counter(r["dataset"] for r in man["problems"])
    unit = {}
    for k, (mode, systems, ds, _) in enumerate(SCHEDULE):
        if mode == "main":
            unit[str(k)] = n[ds] * per[like[ds]]["main"]
        else:
            share = len(systems) / 4
            unit[str(k)] = share * sum(n[d] * per[like[d]]["ablation"] for d in n)
    return {"per_problem_seed_tokens_8b": per, "assumption": "ProofNet and MathOlympiadBench assumed to need as many tokens as "
            "PutnamBench (an upper-side guess); miniF2F as the miniF2F problems of Stage 8B", "tokens_per_second": TPS,
            "unit_tokens": unit, "main_hours": round(sum(v for k, v in unit.items() if SCHEDULE[int(k)][0] == "main") / TPS / 3600, 1),
            "ablation_hours": round(sum(v for k, v in unit.items() if SCHEDULE[int(k)][0] == "ablation") / TPS / 3600, 1)}


def publish(ws, lab: R.Lab, lab8: R.Lab, printer) -> dict:
    protect_8b(ws, lab)
    out = S.analyse(ws, lab, lab8)
    d = D.root(ws)
    path = report.make_bundle(d, ws.cfg.drive_root, "stage8c_results_bundle",
                              [ws.reports_dir / "splits_frozen.json", R.approval_path(lab), lab.root / "analysis" / "multiseed_analysis.md"])
    printer(f"Results bundle updated: {path} | {out['completeness']['summary']}")
    return out


def run(ws, lab: R.Lab, printer=print) -> dict:
    cal = read_json(lab.root / "calibration_frozen.json")
    R.check_approval(lab, cal)                                  # model, engine, precision, GPU class, method code, calibration
    man = D.load_manifest(ws)
    lab8 = lab8c(ws, lab)
    R.check_approval(lab8, cal)
    R.apply_agent(lab8, R.final_scope(SCOPE))
    protect_8b(ws, lab)
    est_p = D.root(ws) / "runtime_estimate.json"
    if not est_p.exists():
        atomic_write_json(est_p, {**estimate(lab, man), "schedule": [[m, s, d, sd] for m, s, d, sd in SCHEDULE],
                                  "manifest": man["fingerprint"], "utc": _dt.datetime.utcnow().isoformat() + "Z"})
    est = read_json(est_p)
    if est["manifest"] != man["fingerprint"]:
        raise pl.StepError("The runtime plan belongs to another manifest. Nothing was started.")
    printer(f"Stage 8C: {man['counts']} new problems | frozen manifest {man['fingerprint'][:16]} | estimate: main {est['main_hours']} h, "
            f"ablations {est['ablation_hours']} h at {TPS:.0f} tok/s (not a guarantee)")
    prog, probe, out, episode = Progress(lab8, cal, man, printer, est), None, None, lab8.episode

    def counted(u, *a, **k):
        r = episode(u, *a, **k)
        prog.add(u.system)
        return r
    lab8.episode = counted
    try:
        for k, (mode, systems, ds, seed) in enumerate(SCHEDULE):
            todo = prog.start(k)
            recs = prog.recs
            printer(f"\n[{k + 1}/{len(SCHEDULE)}] {mode} {', '.join(systems)} | {ds or 'all new problems'} | seed {seed} | {todo} of "
                    f"{len(recs) * len(systems)} episodes to run | checkpoints: {lab8.root / mode / 'episodes'}")
            if not todo:
                continue
            if probe is None:
                from .stage8 import seed_probe
                probe = seed_probe(lab8, printer)
            units = [R.Unit(p, s, seed, BUDGET) for p in recs for s in systems]
            for _ in range(2):                                   # the second pass repeats infrastructure failures only
                r = lab8.run(mode, units, recs, cal, lab8.hardware["profile"]["concurrency"], None, prog)
                if not r["failed_infra"]:
                    break
                prog.start(k)
            if not r["complete"] or r["failed_infra"]:
                raise RuntimeError("This block is not complete. Run the cell again; finished episodes are kept.")
            try:
                out = publish(ws, lab, lab8, printer)
            except pl.StepError:
                raise
            except Exception as exc:  # noqa: BLE001 - a report problem must not stop the runs; the final publish repeats it
                printer(f"The report was not updated ({type(exc).__name__}: {exc}); the experiments continue.")
    finally:
        lab8.__dict__.pop("episode", None)
        lab8.gen.store.flush()
    out = publish(ws, lab, lab8, printer)
    printer(out["markdown"])
    printer("FINISHED. Send stage8c_results_bundle.zip.")
    return out


__all__ = ["BLOCKS", "SCHEDULE", "run", "Path"]
