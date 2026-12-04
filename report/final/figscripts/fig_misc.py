"""Remaining figures.

fig_within_question  synthetic illustration: ordinary vs within-question AUROC (Methods)
fig_families         error overlap within and across model families; cross-model judge accuracy (Results 4.4)
fig_shrinkage        early, small-sample estimates vs larger follow-ups (Discussion)

Sources: followup.json (pair statistics), results.json and confirmation_results.json (judge study),
expb pilot/held-out helpful counts (pilot counts from the Experiment B pilot report; held-out from expb_results.json).
"""
import numpy as np
from matplotlib.lines import Line2D
from style import C, WIDE, err, load, panel_label, plt, save, xgrid


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"mean": p, "lo": c - h, "hi": c + h}


def within_question():
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(WIDE, 2.5))
    nq = 10
    for q in range(nq):
        ax.axvspan(q - 0.4, q + 0.4, color=C["grid"], alpha=0.4, lw=0, zorder=0)
        p_correct, base = 0.92 - 0.085 * q, 0.95 - 0.06 * q
        for _ in range(6):
            correct = rng.random() < p_correct
            conf = np.clip(base + rng.normal(0, 0.035), 0.2, 1.0)
            ax.scatter(q + rng.uniform(-0.18, 0.18), conf, s=20, color=C["gemma"] if correct else C["neutral"],
                       marker="o" if correct else "x", lw=1.2, zorder=2)
    ax.set_xticks(range(nq), [f"Q{q + 1}" for q in range(nq)])
    ax.set_xlim(-0.6, nq - 0.4)
    ax.set_ylim(0.3, 1.05)
    ax.set_xlabel("Questions, ordered from easiest to hardest")
    ax.set_ylabel("Confidence signal\n(e.g. stated confidence)")
    ax.legend(handles=[Line2D([], [], color=C["gemma"], marker="o", ls="none", label="correct answer"),
                       Line2D([], [], color=C["neutral"], marker="x", ls="none", label="incorrect answer")],
              loc="lower left", ncol=2)
    ax.text(nq - 0.5, 1.03, "Pooled over questions, the signal separates correct from incorrect answers\n"
            "(high ordinary AUROC). Within a single question it does not (within-question AUROC ≈ 0.5).",
            ha="right", va="top", fontsize=7.5, color=C["ink2"])
    save(fig, "fig_within_question", WIDE)


def families():
    f = load("followup.json")["pair_stats"]
    res = load("results.json")["judges"]
    conf = load("confirmation_results.json")["primary_303_new_events"]["accuracy"]["pooled"]
    names = ["Gemma", "Qwen", "Llama"]
    keys = {(0, 0): "G-G", (1, 1): "Q-Q", (2, 2): "L-L", (0, 1): "G-Q", (0, 2): "G-L", (1, 2): "Q-L"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.9), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.55})
    M = np.full((3, 3), np.nan)
    for (i, j), k in keys.items():
        M[i, j] = M[j, i] = 100 * f[k]["same_wrong_answer_rate"]["mean"]
    a1.imshow(M, cmap="Purples", vmin=0, vmax=85)
    for (i, j), k in keys.items():
        d = f[k]["same_wrong_answer_rate"]
        for a, b in {(i, j), (j, i)}:
            a1.text(b, a, f"{100 * d['mean']:.0f}%\n[{100 * d['lo']:.0f}–{100 * d['hi']:.0f}]", ha="center", va="center",
                    fontsize=7, color="white" if d["mean"] > 0.45 else C["ink"])
    a1.set_xticks(range(3), names)
    a1.set_yticks(range(3), names)
    a1.tick_params(length=0)
    for s in a1.spines.values():
        s.set_visible(False)
    a1.set_title("(a) Same wrong answer, when\ntwo answers are both wrong", loc="left")
    rows = [("Llama-3.1-8B", res["llama"]["accuracy"]["pooled"], C["llama"], "391 revisions"),
            ("Gemma-3-12B", res["gemma"]["accuracy"]["pooled"], C["gemma"], "391 revisions"),
            ("Qwen3-8B", res["qwen3"]["accuracy"]["pooled"], C["qwen_nt"], "391 revisions"),
            ("Qwen3-8B, thinking\n(development)", res["qwen3_think"]["accuracy"]["pooled"], C["qwen_t"], "88 revisions"),
            ("Qwen3-8B, thinking\n(confirmation)", conf, C["qwen_t"], "303 new revisions")]
    for y, (lab, d, col, n) in enumerate(rows):
        m, e = err(d, 100)
        a2.errorbar([m], [y], xerr=e, color=col, marker="o", ms=6, elinewidth=1.1, capsize=0, ls="none",
                    mfc="white" if "development" in lab else col, mew=1.3)
        a2.text(100 * d["hi"] + 1.2, y, n, va="center", fontsize=7, color=C["ink2"])
    a2.axvline(50, color=C["ink2"], ls=(0, (3, 2)), lw=0.8)
    a2.text(50.8, -0.45, "chance", fontsize=7, color=C["ink2"], va="center")
    a2.set_yticks(range(len(rows)), [r[0] for r in rows])
    a2.set_xlim(40, 112)
    a2.set_xticks([40, 50, 60, 70, 80, 90, 100])
    a2.set_ylim(-0.6, len(rows) - 0.4)
    a2.set_xlabel("Judge picks the correct one of\nthe original and revised answers (%)")
    a2.set_title("(b) Judging Gemma's revisions", loc="left")
    xgrid(a2)
    save(fig, "fig_families", WIDE)


def shrinkage():
    res = load("results.json")["judges"]["qwen3_think"]["accuracy"]["pooled"]
    conf = load("confirmation_results.json")["primary_303_new_events"]["accuracy"]["pooled"]
    summ = load("expb_results.json")["summary"]
    held = {m: (summ[f"{m} debate"]["helpful"], summ[f"{m} debate"]["helpful"] + summ[f"{m} debate"]["harmful"])
            for m in ("qwen_t", "qwen_nt")}
    pilot = {"qwen_t": (71, 102), "qwen_nt": (52, 91)}  # Experiment B development pilot, debate arm
    items = [("Thinking judge picks the correct\nof original and revised answer", res, "88 revisions", conf,
              "303 new revisions"),
             ("Debate, thinking on: share of\ndecisive revisions that help", wilson(*pilot["qwen_t"]),
              f"pilot, {pilot['qwen_t'][1]}", wilson(*held["qwen_t"]), f"held-out, {held['qwen_t'][1]}"),
             ("Debate, thinking off: share of\ndecisive revisions that help", wilson(*pilot["qwen_nt"]),
              f"pilot, {pilot['qwen_nt'][1]}", wilson(*held["qwen_nt"]), f"held-out, {held['qwen_nt'][1]}")]
    fig, ax = plt.subplots(figsize=(WIDE, 3.0))
    for y, (name, a, la, b, lb) in enumerate(items[::-1]):
        ax.plot([100 * a["mean"], 100 * b["mean"]], [y, y], color=C["grid"], lw=3, zorder=1)
        m, e = err(a, 100)
        ax.errorbar([m], [y + 0.13], xerr=e, fmt="o", mfc="white", color=C["ink2"], ms=5, elinewidth=1)
        ax.text(m, y + 0.24, la, ha="center", fontsize=7, color=C["ink2"])
        m, e = err(b, 100)
        ax.errorbar([m], [y - 0.13], xerr=e, fmt="o", color=C["qwen_t"], ms=5, elinewidth=1)
        ax.text(m, y - 0.42, lb, ha="center", fontsize=7, color=C["qwen_t"])
    ax.set_yticks(range(len(items)), [i[0] for i in items[::-1]])
    ax.set_xlim(40, 100)
    ax.set_ylim(-0.75, len(items) - 0.35)
    ax.set_xlabel("Estimated value (%) of the quantity named on each row")
    xgrid(ax)
    ax.legend(handles=[Line2D([], [], color=C["ink2"], marker="o", mfc="white", ls="none", label="first, smaller sample"),
                       Line2D([], [], color=C["qwen_t"], marker="o", ls="none", label="larger follow-up")],
              loc="lower right")
    save(fig, "fig_shrinkage", WIDE)


if __name__ == "__main__":
    within_question(); families(); shrinkage()
