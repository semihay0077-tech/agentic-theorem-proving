"""Seeds 202 and 303 for the approved, unchanged configuration: fixed priority order, progress, resume, results bundle."""
from __future__ import annotations

import datetime as _dt
import re
import shutil
import threading
import time
from collections import Counter

from .. import pipeline as pl
from ..agent.actions import call_seed
from ..agent.prompts import proof_prompt
from ..integrity import atomic_write_json, read_json
from ..model.interfaces import GenerationRequest, SamplingConfig
from . import analysis, multiseed, report
from . import runner as R

SCOPE, SEEDS = "intermediate", [101, 202, 303]
MAIN, FIRST, REST = ["B1", "B2", "B3", "M1"], ["M1_no_cost"], ["M1_no_repair", "M1_no_retrieve", "M1_no_error_features"]
SCHEDULE = [("main", MAIN, 202), ("main", MAIN, 303), ("ablation", FIRST, 202), ("ablation", FIRST, 303),
            ("ablation", REST, 202), ("ablation", REST, 303)]
REF = {"main": 116.6, "first": 13.1, "rest": 41.8}      # minutes, measured with seed 101 on an A100 40 GB
REF_TOKENS, REF_TPS = 4_196_712, 599.8                  # main block of seed 101


def ref_minutes(systems) -> float:
    return REF["main" if systems == MAIN else "first" if systems == FIRST else "rest"]


class Progress:
    """Adds seed, system counts and remaining time to the runner's messages (which contain the throughput)."""

    def __init__(self, lab: R.Lab, cal: dict, n: int, printer):
        self.lab, self.cal, self.n, self.printer, self.lock = lab, cal, n, printer, threading.Lock()

    def start(self, k: int) -> None:
        self.k, (self.mode, self.systems, self.seed) = k, SCHEDULE[k]
        keys = {s: self.lab.run_key(s, self.cal) for s in self.systems}
        self.count = Counter(r["system"] for r in R.latest(self.lab.results(self.mode), keys) if r["seed"] == self.seed)
        self.t0, self.n0 = time.monotonic(), self.lab.gen.new_tokens
        self.todo = self.n * len(self.systems) - sum(self.count.values())

    def add(self, system: str) -> None:
        with self.lock:
            self.count[system] += 1

    def left(self) -> tuple[float, float]:
        """Estimated minutes for this block and for everything that is planned."""
        ref = ref_minutes(self.systems)
        part, dt, new = sum(self.count.values()) / (self.n * len(self.systems)), time.monotonic() - self.t0, self.lab.gen.new_tokens - self.n0
        speed = new / dt / REF_TPS if self.mode == "main" and dt > 600 and new else 1.0
        if part >= 1:
            block = 0.0
        elif self.mode == "main":                        # long episodes end last, so tokens measure progress better than episodes
            tag = re.compile(rf":{self.seed}:[A-Z]+:\d+$")
            tok = sum(d["n_out"] for v in list(self.lab.gen.mem.values()) for d in list(v) if tag.search(d["rid"]))
            block = ref * max(.03, 1 - tok / REF_TOKENS) / speed
        else:
            block = ref * max(.05, 1 - part)
        return block, block + sum(ref_minutes(s) / (speed if m == "main" else 1) for m, s, _ in SCHEDULE[self.k + 1:])

    def __call__(self, msg) -> None:
        self.printer(msg)
        if re.match(r"\[\w+\] \d+/\d+ episodes", str(msg)):
            with self.lock:
                c = dict(self.count)
            b, a = self.left()
            have = sum(c.values())
            self.printer(f"      seed {self.seed} | " + ", ".join(f"{s} {c.get(s, 0)}/{self.n}" for s in self.systems)
                         + f" | done {have}, remaining {self.n * len(self.systems) - have} | about {b:.0f} min left in this block, "
                           f"{a / 60:.1f} h in the whole plan (estimates)")


def seed_probe(lab: R.Lab, printer) -> dict:
    """Short direct calls, never stored as results: the seed must reach the model server and change its output."""
    s, dev = SamplingConfig(**lab.system_cfg("B1")["sampling"]), lab.problems("dev")
    for p in sorted(dev)[:4]:
        g = R.goal_of(dev[p])
        msgs = proof_prompt(g)
        h = GenerationRequest("", msgs, 1, 0, s).prompt_hash()

        def ask(seed):
            req = GenerationRequest(f"probe:{seed}", msgs, 512, call_seed(g.name, seed, "RETRY", 0, h), s)
            return lab.gen.backend.generate([req])[0].text
        t = {x: ask(x) for x in SEEDS}
        if len(set(t.values())) == len(SEEDS):
            rep = {"problem": p, "different_output_for_each_seed": True, "same_output_when_repeated": ask(202) == t[202]}
            printer(f"[seeds] The model server uses the seed: {rep}")
            return rep
    raise pl.StepError("The model server returned the same text for different seeds. Nothing was started.")


def prepare(ws, lab: R.Lab, n: int, printer) -> None:
    """Seed 101 must be complete for exactly this configuration; it is fingerprinted and its bundle is copied once."""
    rows, _, modes = multiseed.load(lab, SCOPE)
    gaps = [f"{s} {len(rows[s].get(101, {}))}/{n}" for s in modes if len(rows[s].get(101, {})) != n]
    if gaps:
        raise pl.StepError(f"Seed 101 is not complete for this configuration ({', '.join(gaps)}). Nothing was started.")
    path, digest = lab.root / "multiseed_plan.json", multiseed.digest(rows, 101)
    if not path.exists():
        if any(r["seed"] in SEEDS[1:] for m in ("main", "ablation") for r in lab.results(m)):
            raise pl.StepError("Results of the new seeds exist without the saved analysis plan. Nothing was started.")
        src, dst = ws.cfg.drive_root / "final_results_bundle.zip", ws.cfg.drive_root / "final_results_bundle_seed101.zip"
        if src.exists() and not dst.exists():
            shutil.copyfile(src, dst)
            printer(f"Backup of the seed-101 bundle: {dst}")
        atomic_write_json(path, {"utc": _dt.datetime.utcnow().isoformat() + "Z", "plan": multiseed.PLAN, "seed_101_digest": digest,
                                 "schedule": [list(x) for x in SCHEDULE], "approval": read_json(R.approval_path(lab))})
        printer("Analysis plan saved before any result of the new seeds")
    elif read_json(path)["seed_101_digest"] != digest:
        raise pl.StepError("The stored seed-101 results have changed. Nothing was started.")
    printer(f"[seed 101] complete ({n * len(modes)} episodes) and unchanged; it will not be run again")


def publish(ws, lab: R.Lab, printer) -> dict:
    rows, recs, _ = multiseed.load(lab, SCOPE)
    if multiseed.digest(rows, 101) != read_json(lab.root / "multiseed_plan.json")["seed_101_digest"]:
        raise pl.StepError("The stored seed-101 results differ from those recorded before the new seeds were started.")
    ready = [s for s in SEEDS if any(len(rows[x].get(s, {})) == len(recs) for x in rows)]
    try:
        analysis.analyse(lab, SCOPE, ready, lambda *_: None)                   # the tables of each seed, as for seed 101
    except Exception as exc:  # noqa: BLE001 - stored episodes are not affected
        printer(f"The per-seed report could not be written: {type(exc).__name__}: {exc}")
    out = multiseed.analyse(lab, SEEDS, SCOPE)
    path = report.make_bundle(lab.root, ws.cfg.drive_root, "final_results_bundle", [ws.reports_dir / "splits_frozen.json", R.approval_path(lab)])
    q = out["completeness"]
    printer(f"Results bundle updated: {path} ({q['finished_episodes']}/{q['planned_episodes']} episodes)")
    return out


def run(ws, lab: R.Lab, printer=print) -> dict:
    if not R.approval_path(lab).exists():
        raise pl.StepError("The approved configuration of seed 101 was not found on Drive. Nothing was started.")
    cal = read_json(lab.root / "calibration_frozen.json")
    n = len(R.select_test(lab, R.check_approval(lab, cal)["main"]))            # also refuses another model, engine, precision, GPU or code
    printer("Configuration, calibration, model, engine and method code are the approved ones")
    prepare(ws, lab, n, printer)
    prog, probe, out, episode = Progress(lab, cal, n, printer), None, None, lab.episode

    def counted(u, *a, **k):
        r = episode(u, *a, **k)
        prog.add(u.system)
        return r
    lab.episode = counted
    try:
        for k, (mode, systems, seed) in enumerate(SCHEDULE):
            prog.start(k)
            printer(f"\n[{k + 1}/{len(SCHEDULE)}] seed {seed}, {mode}: {', '.join(systems)} | {prog.todo} of {n * len(systems)} episodes to run "
                    f"| checkpoints: {lab.root / mode / 'episodes'}")
            if not prog.todo:
                continue
            if probe is None:
                probe = seed_probe(lab, printer)
                R.PartStoreLog(lab.root / "seed_probe.jsonl").append({"utc": _dt.datetime.utcnow().isoformat() + "Z", **probe})
            for _ in range(2):                                                 # the second pass repeats infrastructure failures only
                r = R.run_test_mode(lab, mode, lab.hardware["profile"]["concurrency"], None, prog, systems, [seed])
                if not r["failed_infra"]:
                    break
                prog.start(k)
            if not r["complete"] or r["failed_infra"]:
                raise RuntimeError("This block is not complete. Run the cell again; finished episodes are kept.")
            try:
                out = publish(ws, lab, printer)
            except pl.StepError:
                raise
            except Exception as exc:  # noqa: BLE001 - a report problem must not waste GPU time; it is raised at the end
                out = None
                printer(f"The report was not updated ({type(exc).__name__}: {exc}); the experiments continue.")
                continue
            c = out["comparisons"]["M1 - B3"]["all"]
            printer(f"      M1 - B3 over seeds {c['seeds']}: {c['solve_rate_difference']:+.4f} {c['solve_rate_difference_ci95']}, "
                    f"p {c['sign_flip_exact_p']}")
    finally:
        lab.__dict__.pop("episode", None)
    out = out or publish(ws, lab, printer)
    printer(out["markdown"])
    printer("FINISHED. Send final_results_bundle.zip.")
    return out
