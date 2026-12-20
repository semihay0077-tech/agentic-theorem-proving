"""Stage 9 figures from results/stage9_results.json (PDF + SVG vector, PNG 300 dpi).  python stage9_figures.py --out ."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

# fixed colour per entity (categorical slots 1-4 of the reference palette); text stays in text inks
COL = {"M1": "#257de0", "B3": "#f47230", "B2": "#00b894", "B1": "#f2a600"}
GREY, INK, INK2, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"
SYS = ["B1", "B2", "B3", "M1"]
ABL = ["M1_no_cost", "M1_no_repair", "M1_no_retrieve", "M1_no_error_features"]
ABL_LABEL = {"M1_no_cost": "no cost term", "M1_no_repair": "no REPAIR", "M1_no_retrieve": "no RETRIEVE",
             "M1_no_error_features": "no error features"}
SETS = [("original_143", "Original (n=143)"), ("new_385", "New (n=385)"), ("combined_528", "Combined (n=528)")]
BENCH = [("benchmark:minif2f", "miniF2F (n=227)"), ("benchmark:putnambench", "PutnamBench subset (n=43)"),
         ("benchmark:proofnet", "ProofNet test (n=170)"), ("benchmark:matholympiad", "MathOlympiadBench subset (n=88)")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def save(fig, out, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def forest(ax, rows, xlabel, note=None):
    """rows: (label, diff, lo, hi, p_text). Differences in percentage points, zero line marked."""
    for i, (lab, d, lo, hi, ptxt) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo * 100, hi * 100], [y, y], color=INK2, lw=1.6, solid_capstyle="round")
        ax.plot(d * 100, y, "o", color=INK, ms=5)
        ax.text(1.02, y, ptxt, transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    if note:
        ax.set_title(note, fontsize=8.5, color=INK2, loc="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    base = Path(a.out)
    R = json.loads((base / "results" / "stage9_results.json").read_text(encoding="utf-8"))
    out = base / "figures"
    out.mkdir(exist_ok=True)
    S = R["sets"]

    # F1 benchmark composition
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    names = ["miniF2F", "PutnamBench\n(subset)", "ProofNet\n(test)", "MathOlympiad-\nBench (subset)"]
    orig = [100, 43, 0, 0]
    new = [127, 0, 170, 88]
    ax.barh(names[::-1], orig[::-1], color="#5b5b5b", height=0.6, label="original test set (Stages 7-8B)")
    ax.barh(names[::-1], new[::-1], left=orig[::-1], color="#b5b5b5", height=0.6, label="added in Stage 8C",
            edgecolor="white", linewidth=1)
    for i, (o, n) in enumerate(zip(orig[::-1], new[::-1])):
        ax.text(o + n + 3, i, f"{o + n}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("theorems (each run by 8 systems x 3 seeds)")
    ax.set_xlim(0, 260)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("528 theorems, 12,672 episodes", fontsize=9, loc="left", color=INK)
    save(fig, out, "F01_benchmark_composition")

    # F2 main results: solve rate by system and set, seeds as dots
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
    for ax, (key, lab) in zip(axes, SETS):
        st = S[key]["systems"]
        n = S[key]["n"]
        for i, s in enumerate(SYS):
            rates = [x / n * 100 for x in st[s]["solved_per_seed"]]
            m = st[s]["micro_solve_rate"] * 100
            ax.bar(i, m, color=COL[s], width=0.62)
            ax.plot([i] * 3, rates, "o", ms=3, color="white", mec=INK, mew=0.6)
            ax.text(i, max(max(rates), m) + 1.5, f"{m:.1f}", ha="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(4))
        ax.set_xticklabels(SYS)
        ax.set_ylim(0, max(st[s]["micro_solve_rate"] for s in SYS) * 100 * 1.18)
        ax.set_title(lab, fontsize=9, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Lean-verified solve rate (%)\nmean of 3 seeds; dots = seeds")
    save(fig, out, "F02_main_results")

    # F3 benchmark-specific M1-B3
    rows = []
    hol = R["benchmark_holm_M1_vs_B3"]["holm"]
    for key, lab in BENCH:
        c = S[key]["comparisons"]["M1 - B3"]
        b = key.split(":")[1]
        rows.append((lab, c["difference"], *c["difference_ci95"],
                     f"p={c['sign_flip_exact_p']:.3g}, Holm={hol[b]:.3g}, +{c['better_worse_equal'][0]}/-{c['better_worse_equal'][1]}"))
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    forest(ax, rows, "M1 - B3 solve-rate difference (percentage points), 95% theorem-clustered bootstrap CI",
           "Secondary/exploratory: per-benchmark M1 vs B3 (Holm over 4 benchmarks); +/- = theorems better/worse for M1")
    save(fig, out, "F03_benchmark_specific_M1_vs_B3")

    # F4 primary and secondary comparisons
    rows = []
    for key, lab in [("new_385", "New 385"), ("original_143", "Original 143"), ("combined_528", "Combined 528")]:
        for comp in ("M1 - B3", "M1 - B1", "M1 - B2"):
            c = S[key]["comparisons"][comp]
            tag = "PRIMARY " if (key == "new_385" and comp == "M1 - B3") else ""
            h = f", Holm={c['holm']:.3g}" if c["holm"] is not None else ""
            rows.append((f"{tag}{lab}: {comp}", c["difference"], *c["difference_ci95"], f"p={c['sign_flip_exact_p']:.3g}{h}"))
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    forest(ax, rows, "solve-rate difference (percentage points), 95% CI",
           "Exact paired sign-flip test on seed-averaged theorem outcomes; Holm within the M1-B1/M1-B2 family")
    save(fig, out, "F04_primary_secondary_comparisons")

    # F5 ablations
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    rows = []
    for key, lab in [("new_385", "New"), ("original_143", "Original"), ("combined_528", "Combined")]:
        for x in ABL:
            c = S[key]["comparisons"][f"{x} - M1"]
            rows.append((f"{lab}: {ABL_LABEL[x]}", c["difference"], *c["difference_ci95"],
                         f"p={c['sign_flip_exact_p']:.3g}, Holm={c['holm']:.3g}"))
    forest(ax, rows, "ablation - M1 solve-rate difference (percentage points), 95% CI",
           "Negative = removing the component lowered the solve rate; Holm over the 4 ablations within each set")
    save(fig, out, "F05_ablations")

    # F6 success-cost curves
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for ax, key, lab in zip(axes, ("new_385", "combined_528", "benchmark:proofnet"), ("New (n=385)", "Combined (n=528)", "ProofNet (n=170)")):
        cv = R["curves"][key]
        g = [x / 1000 for x in cv["grid"]]
        for s in SYS:
            ax.plot(g, [v * 100 for v in cv["rates"][s]], color=COL[s], lw=2 if s in ("M1", "B3") else 1.2, label=s)
        ax.set_title(lab, fontsize=9, loc="left")
        ax.set_xlabel("generated tokens (thousands)")
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, 33)
    axes[0].set_ylabel("solved within budget (%)")
    axes[-1].legend(loc="lower right", fontsize=7.5)
    fig.text(0.01, -0.16, "B1 (yellow) nearly coincides with B3 and is hidden beneath it. Anytime curves: an episode counts as solved at budget b if it was solved with at most b generated tokens in the "
             "32,768-token run.\nThey approximate, but are not identical to, separate runs at smaller budgets.", fontsize=7, color=INK2)
    save(fig, out, "F06_success_cost_curves")

    # F7 action distributions (after the shared first attempt)
    act = [r for r in R["actions"] if r["seed"] == "all" and r["benchmark"] == "all"]
    order = ["RETRY", "REPAIR", "RETRIEVE", "REPLAN", "SKETCH", "LEMMA", "ASSEMBLE"]
    acol = {"RETRY": "#9a9a9a", "REPAIR": "#257de0", "RETRIEVE": "#00b894", "REPLAN": "#6a4ce2", "SKETCH": "#f47230",
            "LEMMA": "#f2a600", "ASSEMBLE": "#ec4647"}
    systems = SYS + ABL
    tot = defaultdict(dict)
    for r in act:
        tot[r["system"]][r["action"]] = r["n"]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    left = [0.0] * len(systems)
    labels = [s if s in SYS else ABL_LABEL[s] for s in systems]
    for a_ in order:
        vals = [tot[s].get(a_, 0) / max(1, sum(tot[s].values())) * 100 for s in systems]
        if not any(vals):
            continue
        ax.barh(labels[::-1], vals[::-1], left=left[::-1], color=acol[a_], label=a_, edgecolor="white", linewidth=1, height=0.65)
        left = [x + v for x, v in zip(left, vals)]
    for i, s in enumerate(systems[::-1]):
        ax.text(101, i, f"n={sum(tot[s].values()):,}", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0, 112)
    ax.set_xlabel("share of actions after the shared first attempt (%), all 528 theorems x 3 seeds")
    ax.legend(ncol=7, fontsize=7, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    ax.grid(axis="y", visible=False)
    save(fig, out, "F07_action_distributions")

    # F7b M1 actions by benchmark
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    bm = [b for b, _ in BENCH]
    bl = ["miniF2F", "PutnamBench", "ProofNet", "MathOlympiad"]
    left = [0.0] * 4
    per = {b.split(":")[1]: {r["action"]: r["n"] for r in R["actions"] if r["system"] == "M1" and r["seed"] == "all"
                             and r["benchmark"] == b.split(":")[1]} for b in bm}
    for a_ in ("RETRY", "REPAIR", "RETRIEVE", "REPLAN"):
        vals = [per[b.split(":")[1]].get(a_, 0) / max(1, sum(per[b.split(":")[1]].values())) * 100 for b in bm]
        ax.barh(bl[::-1], vals[::-1], left=left[::-1], color=acol[a_], label=a_, edgecolor="white", linewidth=1, height=0.6)
        left = [x + v for x, v in zip(left, vals)]
    for i, b in enumerate(bm[::-1]):
        ax.text(101, i, f"n={sum(per[b.split(':')[1]].values()):,}", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0, 114)
    ax.set_xlabel("M1: share of routed actions by benchmark (%)")
    ax.legend(ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    ax.grid(axis="y", visible=False)
    save(fig, out, "F07b_M1_actions_by_benchmark")

    # F8 error category x action (M1) heatmap + first-attempt categories by benchmark
    cats = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"]
    cname = {"E1": "syntax", "E2": "unknown ident.", "E3": "type mismatch", "E4": "instance", "E5": "unsolved goals",
             "E6": "tactic failure", "E7": "timeout", "E8": "no code", "E9": "rejected", "E10": "other"}
    M = {(r["action"], r["category_before"]): r for r in R["actions_by_category"] if r["system"] == "M1" and r["benchmark"] == "all"}
    acts = ["RETRY", "REPAIR", "RETRIEVE", "REPLAN"]
    import numpy as np
    grid = np.array([[M.get((a_, k), {"n": 0})["n"] for k in cats] for a_ in acts], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.45})
    ax = axes[0]
    im = ax.imshow(grid, cmap="Blues", aspect="auto")
    for i in range(len(acts)):
        for j in range(len(cats)):
            n = int(grid[i, j])
            if n:
                s_ = M[(acts[i], cats[j])]["success"]
                ax.text(j, i, f"{n}\n({s_})", ha="center", va="center", fontsize=6,
                        color="white" if grid[i, j] > grid.max() * 0.55 else INK)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([f"{k} {cname[k]}" for k in cats], fontsize=6.5, rotation=45, ha="right")
    ax.set_yticks(range(len(acts)))
    ax.set_yticklabels(acts)
    ax.grid(False)
    ax.set_title("M1: action chosen x Lean error before it\ncount (successes), 3 seeds", fontsize=8, loc="left")
    ax = axes[1]
    fc = R["first_attempt_error_categories"]
    bnames = ["minif2f", "putnambench", "proofnet", "matholympiad"]
    left = [0.0] * 4
    ccol = plt.get_cmap("tab10")
    for j, k in enumerate(cats):
        vals = [fc[b].get(k, 0) / sum(fc[b].values()) * 100 for b in bnames]
        ax.barh(["miniF2F", "Putnam", "ProofNet", "MathOlymp."][::-1], vals[::-1], left=left[::-1], color=ccol(j), label=k,
                edgecolor="white", linewidth=0.6, height=0.6)
        left = [x + v for x, v in zip(left, vals)]
    ax.set_xlim(0, 100)
    ax.set_xlabel("error category of failed first attempts (%)")
    ax.legend(ncol=5, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1)
    ax.grid(axis="y", visible=False)
    save(fig, out, "F08_error_categories_and_actions")

    # F9 seed-wise stability
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    keys = [("original_143", "Original"), ("new_385", "New"), ("combined_528", "Combined"), ("benchmark:proofnet", "ProofNet")]
    for i, (k, lab) in enumerate(keys):
        ps = S[k]["comparisons"]["M1 - B3"]["per_seed"]
        for j, sd in enumerate(("101", "202", "303")):
            ax.plot(i + (j - 1) * 0.12, ps[sd]["difference"] * 100, "o", color=["#257de0", "#00b894", "#6a4ce2"][j],
                    ms=6, label=f"seed {sd}" if i == 0 else None)
        ax.plot([i - 0.25, i + 0.25], [S[k]["comparisons"]["M1 - B3"]["difference"] * 100] * 2, color=INK, lw=1.5,
                label="mean" if i == 0 else None)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([x[1] for x in keys])
    ax.set_ylabel("M1 - B3 (percentage points)")
    ax.legend(fontsize=7.5, ncol=4, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, out, "F09_seed_stability")

    # F10 REPLAN outcomes (M1 family)
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    kinds = ["sketch_was_complete_proof", "assembled_from_proved_lemmas", "lemma_unproven", "assembly_failed", "out_of_budget"]
    syslist = ["M1", "M1_no_cost", "M1_no_error_features", "M1_no_repair", "M1_no_retrieve"]
    rep = R["replan"]
    inv = {s: sum(v for k, v in rep.get(s, {}).items() if k.startswith("invalid_sketch")) for s in syslist}
    cols = {"sketch_was_complete_proof": "#257de0", "assembled_from_proved_lemmas": "#008a17", "lemma_unproven": "#f2a600",
            "assembly_failed": "#ec4647", "out_of_budget": "#9a9a9a", "invalid sketch": "#d0d0d0"}
    left = [0] * len(syslist)
    labs = [s if s == "M1" else ABL_LABEL[s] for s in syslist]
    for k in kinds + ["invalid sketch"]:
        vals = [inv[s] if k == "invalid sketch" else rep.get(s, {}).get(k, 0) for s in syslist]
        ax.barh(labs[::-1], vals[::-1], left=left[::-1], color=cols[k], label=k.replace("_", " "), edgecolor="white", linewidth=0.8, height=0.6)
        left = [x + v for x, v in zip(left, vals)]
    for i, s in enumerate(syslist[::-1]):
        ax.text(left[::-1][i] + 8, i, str(left[::-1][i]), va="center", fontsize=7.5, color=INK2)
    ax.set_xlabel("REPLAN actions, all 528 theorems x 3 seeds")
    ax.legend(ncol=3, fontsize=7, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    ax.grid(axis="y", visible=False)
    save(fig, out, "F10_replan_outcomes")

    # F11 ProofNet
    pn = S["benchmark:proofnet"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.55})
    ax = axes[0]
    for i, s in enumerate(SYS):
        m = pn["systems"][s]["micro_solve_rate"] * 100
        ax.bar(i, m, color=COL[s], width=0.62)
        ax.plot([i] * 3, [x / 170 * 100 for x in pn["systems"][s]["solved_per_seed"]], "o", ms=3, color="white", mec=INK, mew=0.6)
        ax.text(i, max(m, max(x / 170 * 100 for x in pn["systems"][s]["solved_per_seed"])) + 0.7, f"{m:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(SYS)
    ax.set_ylim(0, 22)
    ax.set_ylabel("solve rate (%)")
    ax.set_title("ProofNet test (n=170)", fontsize=9, loc="left")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    diff = R["proofnet_differing_theorems"]
    diff = sorted(diff, key=lambda x: (x["M1_solved_seeds"] - x["B3_solved_seeds"]), reverse=True)
    for i, x in enumerate(diff):
        y = len(diff) - 1 - i
        ax.plot([x["B3_solved_seeds"], x["M1_solved_seeds"]], [y, y], color="#bbbbbb", lw=2)
        ax.plot(x["B3_solved_seeds"], y, "o", color=COL["B3"], ms=5, label="B3" if i == 0 else None)
        ax.plot(x["M1_solved_seeds"], y, "o", color=COL["M1"], ms=5, label="M1" if i == 0 else None)
    ax.set_yticks(range(len(diff)))
    ax.set_yticklabels([x["problem_id"].split("/")[1] for x in diff][::-1], fontsize=6.5)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("seeds solved (of 3)")
    ax.set_title("the 11 theorems with different outcomes\n(159 equal; none favour B3)", fontsize=8, loc="left")
    ax.set_xlim(-0.3, 3.3)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, out, "F11_proofnet")

    # F12 architecture / routing flowchart
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f3f6fb", ec="#5b7fa8", fs=6.6, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, text=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#5b5b5b", lw=0.9))
        if text:
            ax.text((x1 + x2) / 2 + 1, (y1 + y2) / 2, text, fontsize=6.5, color=INK2)

    box(1, 48, 18, 9, "Lean 4 theorem\n(frozen statement,\nE1 environment)", bold=False)
    box(24, 48, 20, 9, "Shared first attempt\nRETRY (<=16,384 tok)\nsame for all systems")
    box(49, 48, 20, 9, "Lean verification\nT1 REPL + T2 compile,\nstatement match, axioms")
    box(75, 48, 22, 9, "Verified: stop\n(accepted proof)", fc="#eef7ee", ec="#4a8a4a")
    arrow(19, 52.5, 24, 52.5)
    arrow(44, 52.5, 49, 52.5)
    arrow(69, 52.5, 75, 52.5, "ok")
    box(49, 31, 20, 11, "State: error category E1-E10,\nfirst-error position rho,\naction history, failures,\nremaining budget")
    arrow(59, 48, 59, 42, "fail")
    box(18, 31, 26, 11, "M1 router: over eligible actions a\nmaximise score(a) =\np(a|E) m(a) / (c(a) + 1)", fc="#fff6ec", ec="#c27a2c")
    arrow(49, 36.5, 44, 36.5)
    acts = [("RETRY\nfresh proof", 2), ("REPAIR\nfrom Lean errors", 26), ("RETRIEVE\nBM25 top-5 lemmas", 50), ("REPLAN\nsketch + lemmas", 74)]
    for t, x in acts:
        box(x, 13, 22, 8, t)
        arrow(31, 31, x + 11, 21)
    box(8, 1, 72, 7, "Charge generated tokens; Lean-verify the new candidate;\nstop when verified or fewer than 1,024 of 32,768 tokens remain",
        fc="#f7f7f7", ec="#9a9a9a", fs=6.6)
    for _, x in acts:
        arrow(x + 11, 13, 44, 8.6)
    ax.plot([80.8, 98, 98], [4.5, 4.5, 36.5], color="#5b5b5b", lw=0.9)
    ax.annotate("", xy=(69.6, 36.5), xytext=(98, 36.5), arrowprops=dict(arrowstyle="-|>", color="#5b5b5b", lw=0.9))
    ax.text(97, 26, "next\nstep", fontsize=6.5, color=INK2, ha="right")
    ax.text(73, 46, "Baselines: B1 always RETRY; B2 REPAIR, REPAIR, RETRY;\nB3 attempt vs. new breakdown: q(s) - lambda c(s) >= 0",
            fontsize=6.3, color=INK2, va="top")
    save(fig, out, "F12_architecture_flowchart")
    print("figures written to", out)


if __name__ == "__main__":
    main()
