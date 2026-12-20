"""Throughput benchmark on development problems outside the pilot, and the pilot size that follows from it.

1. speed: 512-token generations at increasing concurrency; 2. sample: complete proof attempts with the real token limit, checked
by Lean. The result is stored on Drive and is valid for this backend, precision and GPU only."""
from __future__ import annotations

import datetime as _dt
import time
from concurrent.futures import ThreadPoolExecutor

from ..agent.actions import call_seed
from ..agent.prompts import proof_prompt
from ..integrity import atomic_write_json, read_json
from ..model.interfaces import GenerationRequest, SamplingConfig
from .runner import final_scope, gpu_context, goal_of, load_experiment, plan_path, read_plan

PILOT_HOURS = 10.0                 # the pilot is made as large as fits into this time, estimated from above
SIZES = ((8, 8), (6, 6), (4, 4))


def sample_problems(lab, n_mini: int, n_putnam: int) -> list[dict]:
    pilot = set(lab.problems("pilot"))
    dev = [r for p, r in sorted(lab.problems("dev").items()) if p not in pilot]
    out = []
    for ds, n in (("minif2f", n_mini), ("putnambench", n_putnam)):
        recs = [r for r in dev if r["dataset"] == ds]
        out += recs[:: max(1, len(recs) // n)][:n] if n else []
    return out


def pilot_tokens(exp: dict, caps: dict, n: int, mean_attempt: float) -> int:
    """Upper estimate. B1 and the first attempts of the others reuse the attempt pools."""
    pools = n * exp["pool_attempts"] * min(mean_attempt, caps["RETRY"])
    return int(pools + n * 4 * max(0, exp["budget"] - min(mean_attempt, caps["RETRY"])))


def run(lab, levels: tuple | None = None, sample: tuple = (8, 4), printer=print) -> dict:
    be, s = lab.gen.backend, SamplingConfig(**lab.cfg["common"]["sampling"])
    if read_plan(lab):
        printer("A benchmark for this GPU and backend is already on Drive; measuring again.")
    recs = sample_problems(lab, *sample)
    top = lab.hardware["profile"]["max_num_seqs"]
    speed = []
    for c in levels or sorted({1, max(1, top // 3), max(1, 2 * top // 3), top}):
        reqs = [GenerationRequest(f"speed{c}:{i}", proof_prompt(goal_of(recs[i % len(recs)])), 512, 5000 + i, s) for i in range(c)]
        t0 = time.monotonic()
        with ThreadPoolExecutor(c) as ex:
            res = list(ex.map(lambda q: be.generate([q])[0], reqs))
        dt = max(time.monotonic() - t0, 1e-3)
        speed.append({"concurrency": c, "tokens": sum(r.generated_tokens for r in res), "seconds": round(dt, 1),
                      "tokens_per_second": round(sum(r.generated_tokens for r in res) / dt, 1)})
        printer(f"[speed] {c} at a time: {speed[-1]['tokens_per_second']} tokens/s")
    best = max(speed, key=lambda x: x["tokens_per_second"])
    # the smallest concurrency within 5 % of the best one: fewer preemptions, less waiting for Lean
    conc = min(x["concurrency"] for x in speed if x["tokens_per_second"] >= 0.95 * best["tokens_per_second"])

    cap = 16384 if best["tokens_per_second"] >= 80 else 8192
    printer(f"[sample] {len(recs)} complete proof attempts, at most {cap} tokens each; upper limit "
            f"{len(recs) * cap / best['tokens_per_second'] / 60:.0f} min")
    n0, t0 = lab.gen.new_tokens, time.monotonic()

    def attempt(r):
        g = goal_of(r)
        msgs = proof_prompt(g)
        ph = GenerationRequest("", msgs, 1, 0, s).prompt_hash()
        a = lab.gen.generate([GenerationRequest(f"{g.name}:bench", msgs, cap, call_seed(g.name, 101, "RETRY", 0, ph), s)])[0]
        t_gen = time.monotonic() - t0
        _, fb = lab.verifier.check_output(g, a.text, True)
        return {"problem": r["problem_id"], "dataset": r["dataset"], "tokens": a.generated_tokens, "finish": a.finish_reason,
                "proved": fb.ok, "category": fb.category, "lean_t1": fb.t1_seconds, "lean_t2": fb.t2_seconds,
                "infra": fb.infra, "timeout": fb.timeout, "cached": bool(a.meta.get("cached")), "generated_after_s": round(t_gen, 1)}
    with ThreadPoolExecutor(conc) as ex:
        rows = list(ex.map(attempt, recs))
    lab.gen.store.flush()
    new, sec = lab.gen.new_tokens - n0, max(r["generated_after_s"] for r in rows)
    sustained = round(new / sec, 1) if new > 5000 and sec else None
    tps = sustained or round(0.8 * best["tokens_per_second"], 1)
    mean = sum(r["tokens"] for r in rows) / len(rows)

    # ---- pilot size: the full pilot if it fits, otherwise the reduced one, as large as fits
    caps = lab.base_cfg["common"]["caps"]
    full = load_experiment("pilot")
    hours = {"pilot": round(pilot_tokens(full, caps, 40, mean) / tps / 3600, 1)}
    t4 = load_experiment("pilot_t4")
    for a, b in SIZES:
        hours[f"pilot_t4 {a}+{b}"] = round(pilot_tokens(t4, t4["agent_common"]["caps"], a + b, mean) / tps / 3600, 1)
    if hours["pilot"] <= PILOT_HOURS or lab.hardware["profile"]["precision"] != "nf4":
        pilot = {"name": "pilot"}
    else:
        a, b = next((x for x in SIZES if hours[f"pilot_t4 {x[0]}+{x[1]}"] <= PILOT_HOURS), SIZES[-1])
        pilot = {"name": "pilot_t4", "problems": {"minif2f": a, "putnambench": b}}
    scope = final_scope("t4")
    per = (len(scope["main"]["systems"]) + len(scope["ablation"]["systems"])) * scope["main"]["budget"]
    main = {str(n): round(n * per / tps / 3600, 1) for n in (30, 60, 100, 143)}
    plan = {"context": gpu_context(lab), "utc": _dt.datetime.utcnow().isoformat() + "Z", "speed": speed, "concurrency": conc,
            "sample": rows, "sample_cap": cap, "mean_attempt_tokens": round(mean, 1), "sustained_tokens_per_second": sustained,
            "tokens_per_second_used": tps, "pilot": pilot, "pilot_hours_upper": hours, "main_t4_hours_upper_by_problems": main,
            "hardware": lab.hardware}
    atomic_write_json(plan_path(lab), plan)
    lab.hardware["profile"]["concurrency"] = conc
    n = len(rows)
    within = {b: f"{sum(r['finish'] == 'stop' and r['tokens'] <= b for r in rows)}/{n}" for b in (4096, 8192, 16384) if b <= cap}
    printer(f"[result] sustained {sustained} tokens/s (used for estimates: {tps}); chosen concurrency {conc}\n"
            f"[result] attempts: {sum(r['proved'] for r in rows)}/{n} proved; mean {mean:.0f} tokens; finished within {within}\n"
            f"[result] Lean: slowest T1 {max(r['lean_t1'] for r in rows):.0f} s, slowest T2 {max(r['lean_t2'] for r in rows):.0f} s, "
            f"{sum(r['timeout'] for r in rows)} timeouts, {sum(r['infra'] for r in rows)} infrastructure failures\n"
            f"[plan] pilot, hours at most: {hours} -> chosen: {pilot}\n"
            f"[plan] T4 main scope + cost ablation, hours at most, by number of test problems: {main}")
    return plan


__all__ = ["pilot_tokens", "read_json", "run"]
