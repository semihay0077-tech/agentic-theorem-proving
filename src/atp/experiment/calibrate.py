"""Calibration from development episodes only: M1 tables, B3 logistic model and B3 lambda.

B3 gets the same effort as M1: its model uses the reference hyper-parameters (standardised features, L2 logistic
regression with C = 1) and lambda is chosen by replaying the router on the recorded i.i.d. attempts."""
from __future__ import annotations

import math
import random
from collections import defaultdict

from ..agent.features import attempt_features
from ..agent.policies import logistic
from ..agent.state import ACTIONS, REPLAN, RETRY

LAMBDAS = [0.0, 1e-6, 2e-6, 4e-6, 7e-6, 1e-5, 1.5e-5, 2e-5, 3e-5, 5e-5, 1e-4, 1e-3]
# Used only before any development data exist (the first EXPLORE run does not use them at all).
PRIOR = {"p_marginal": {"RETRY": 0.15, "REPAIR": 0.15, "RETRIEVE": 0.12, "REPLAN": 0.10}, "p_table": {},
         "mean_tokens": {"RETRY": 6000.0, "REPAIR": 5000.0, "RETRIEVE": 6000.0, "REPLAN": 14000.0},
         "b3_model": {"type": "constant", "value": 0.1}, "b3_lambda": 1e-5, "source": "uninformed prior"}


def m1_tables(episodes: list[dict], alpha: float = 5.0) -> dict:
    """p(success of a | last category k) with shrinkage to the marginal rate; mean tokens per action."""
    S, N, SM, NM, T = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(list)
    for e in episodes:
        for r in e["history"][1:]:                         # the shared first attempt has no preceding error state
            a, k = r["action"], r["category_before"]
            if a not in ACTIONS or not r["calls"] or r["reason"] == "out_of_budget":
                continue
            ok = int(r["success"])
            NM[a] += 1; SM[a] += ok; T[a].append(r["tokens_out"])
            if k:
                N[a, k] += 1; S[a, k] += ok
    marg, mean = {}, {}
    for a in ACTIONS:
        pr = PRIOR["p_marginal"][a]
        marg[a] = (SM[a] + 2 * pr) / (NM[a] + 2)
        mean[a] = (sum(T[a]) + 2 * PRIOR["mean_tokens"][a]) / (len(T[a]) + 2)
    table = {f"{a}|{k}": (S[a, k] + alpha * marg[a]) / (n + alpha) for (a, k), n in N.items()}
    return {"p_marginal": marg, "p_table": table, "mean_tokens": mean,
            "counts": {a: {"n": NM[a], "success": SM[a]} for a in ACTIONS}}


def fit_logistic(X: list[list[float]], y: list[int], C: float = 1.0) -> dict:
    """Same objective as scikit-learn's LogisticRegression(C) on standardised features (intercept not penalised)."""
    if not y or len(set(y)) < 2:
        return {"type": "constant", "value": float(y[0]) if y else 0.1, "n": len(y)}
    d, n = len(X[0]), len(X)
    mean = [sum(r[j] for r in X) / n for j in range(d)]
    scale = [math.sqrt(sum((r[j] - mean[j]) ** 2 for r in X) / n) or 1.0 for j in range(d)]
    Z = [[1.0] + [(r[j] - mean[j]) / scale[j] for j in range(d)] for r in X]
    w = [0.0] * (d + 1)
    for _ in range(100):                                   # Newton steps
        g = [0.0] + [w[j] / C for j in range(1, d + 1)]
        H = [[(1.0 / C if i == j and i else 0.0) for j in range(d + 1)] for i in range(d + 1)]
        for z, t in zip(Z, y):
            p = 1 / (1 + math.exp(-max(-30, min(30, sum(a * b for a, b in zip(w, z))))))
            for i in range(d + 1):
                g[i] += (p - t) * z[i]
                for j in range(d + 1):
                    H[i][j] += p * (1 - p) * z[i] * z[j]
        step = _solve(H, g)
        w = [a - b for a, b in zip(w, step)]
        if max(abs(x) for x in step) < 1e-10:
            break
    return {"type": "logistic_regression", "intercept": w[0], "coef": w[1:], "mean": mean, "scale": scale, "n": n,
            "positives": sum(y), "features": ["normalized_similarity", "error_diversity", "1/num_attempts"]}


def _solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for i in range(n):
        M[i][i] += 1e-12
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [a - f * c for a, c in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


def attempt_rows(pools: list[list[dict]], hot_start: int = 2, shuffles: int = 20, seed: int = 0):
    """Training rows from i.i.d. attempt pools: features after n >= hot_start failures -> success of the next attempt.

    Like the reference, rows come from random orders of recorded attempts; a trajectory stops at its first success."""
    rng, X, y = random.Random(seed), [], []
    for pool in pools:
        for _ in range(shuffles if len(pool) > hot_start else 0):
            order = rng.sample(pool, len(pool))
            for n, nxt in enumerate(order):
                if n >= hot_start:
                    X.append(attempt_features([a["code"] for a in order[:n]], [a["errors"] for a in order[:n]]))
                    y.append(int(nxt["ok"]))
                if nxt["ok"]:
                    break
    return X, y


def select_lambda(model: dict, pools: list[list[dict]], breakdowns: list[dict], budget: int, hot_start: int,
                  max_breakdowns: int, reps: int = 60, seed: int = 0) -> dict:
    """Replay the router on recorded attempts and breakdown outcomes; ties go to the larger lambda."""
    by = defaultdict(list)
    for b in breakdowns:
        by[b["problem"]].append(b)
    rates = {}
    for lam in LAMBDAS:
        rng, solved, total = random.Random(seed), 0, 0     # common random numbers across lambda values
        for pool in pools:
            bd = by.get(pool[0]["problem"]) or breakdowns
            for _ in range(reps):
                total += 1
                used, tried, nb = 0, [], 0
                order = rng.sample(pool, len(pool))
                for _step in range(60):
                    n = len(tried)
                    if n >= hot_start:
                        f = attempt_features([a["code"] for a in tried[:6]], [a["errors"] for a in tried[:6]])
                        f[2] = 1.0 / n
                        go = logistic(model, f) - lam * sum(a["tokens"] for a in tried) / n >= 0
                    else:
                        go = True
                    if go or nb >= max_breakdowns or not bd:
                        a = order[n] if n < len(order) else rng.choice(pool)
                        tried.append(a)
                    else:
                        a = rng.choice(bd)
                        nb += 1
                    used += a["tokens"]
                    if used > budget:
                        break
                    if a["ok"]:
                        solved += 1
                        break
        rates[lam] = solved / max(1, total)
    best = max(LAMBDAS, key=lambda x: (round(rates[x], 6), x))
    return {"lambda": best, "dev_replay_solve_rate": {str(k): round(v, 4) for k, v in rates.items()}}


def calibrate(episodes: list[dict], pools: list[list[dict]], budget: int, hot_start: int = 2, max_breakdowns: int = 4) -> dict:
    m1 = m1_tables([e for e in episodes if e["system"] == "EXPLORE"])
    X, y = attempt_rows(pools, hot_start)
    model = fit_logistic(X, y)
    bds = []
    for e in episodes:
        cur = None
        for r in e["history"]:
            if r["action"] == REPLAN and r["calls"] and r["reason"] != "out_of_budget":
                bds.append({"problem": e["problem_id"], "tokens": r["tokens_out"], "ok": r["success"]})
            elif r["action"] == "SKETCH":                  # B3 breakdown = sketch + its lemma attempts + assembly
                cur = {"problem": e["problem_id"], "tokens": r["tokens_out"], "ok": r["success"]}
                bds.append(cur)
            elif r["action"] in ("LEMMA", "ASSEMBLE") and cur:
                cur["tokens"] += r["tokens_out"]
                cur["ok"] = cur["ok"] or r["success"]
    lam = select_lambda(model, pools, bds, budget, hot_start, max_breakdowns) if pools else \
        {"lambda": PRIOR["b3_lambda"], "dev_replay_solve_rate": {}}
    return {**m1, "b3_model": model, "b3_lambda": lam["lambda"], "b3_lambda_replay": lam["dev_replay_solve_rate"],
            "b3_training_rows": len(y), "n_breakdowns": len(bds), "budget": budget,
            "n_attempt_pools": len(pools), "source": "development episodes"}


__all__ = ["PRIOR", "calibrate", "fit_logistic", "m1_tables", "select_lambda", "RETRY"]
