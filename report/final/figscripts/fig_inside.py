"""Figures for the 'inside a reasoning model' section and Figure 1(d).

fig_probe_signal      probe vs outside signals at the end of reasoning (both modes, both targets)
fig_probe_robustness  methods, layers, timing (reading vs after reasoning), new questions
fig_panel_rules       using the probe to pick a panel's answer
"""
import numpy as np
from matplotlib.patches import Patch
from style import C, load, save, ygrid, xgrid, err, plt

V = {m: load(f"expb_probe_v2_{m}.json") for m in ("qwen_nt", "qwen_t")}
TGT = [("correctness", "Is this agent's final answer right?"),
       ("helpful_harmful", "Did this agent's change of mind help?")]
MODES = [("qwen_nt", "thinking off"), ("qwen_t", "thinking on")]


def probe_signal():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    bars = [("output", C["light"], "model's own signals\n(confidence, answer probabilities, length)"),
            ("output+peer", C["neutral"], "... plus agreement with peers"),
            ("auto", None, "probe on activations")]
    for ax, (tgt, title) in zip(axs, TGT):
        for i, (mode, mlab) in enumerate(MODES):
            T = V[mode]["targets"][tgt]
            for j, (key, col, _) in enumerate(bars):
                d = (T["auto"] if key == "auto" else T["baselines"][key])["within_question_auroc"]
                x = i + (j - 1) * 0.27
                m, e = err(d)
                ax.bar(x, m, 0.25, color=col or C[mode])
                ax.errorbar(x, m, yerr=e, color=C["ink"], lw=0.8)
                if key == "auto":
                    ax.text(x, d["hi"] + 0.01, f"{m:.2f}", ha="center", fontsize=7, color=C[mode], weight="bold")
        ax.axhline(0.5, ls="--", lw=0.8, color=C["ink2"])
        ax.set_xticks(range(2), ["Qwen3-8B\nthinking off", "Qwen3-8B\nthinking on"])
        ax.set_ylim(0.4, 0.78)
        ax.set_title(title, loc="left")
        ygrid(ax)
    axs[0].set_ylabel("Ranks right above wrong\n(within-question AUROC)")
    fig.legend([Patch(color=C["light"]), Patch(color=C["neutral"]), Patch(color=C["qwen_t"])],
               [b[2] for b in bars], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13), fontsize=7)
    fig.tight_layout()
    save(fig, "fig_probe_signal")


def probe_robustness():
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [1.3, 0.9, 1.45]})
    T = V["qwen_t"]["targets"]["correctness"]
    base = T["baselines"]["output+peer"]["within_question_auroc"]["mean"]
    # (a) every probe method
    meths = [("l2", "logistic (L2)"), ("l1", "logistic (L1)"), ("lda", "shrinkage LDA"), ("dm", "difference of means"),
             ("cp", "contrast pairs"), ("pca64", "PCA-64 + logistic"), ("mlp", "small neural net")]
    ax = axs[0]
    for i, (k, lab) in enumerate(meths):
        m, e = err(T["fixed_method"][k]["within_question_auroc"])
        ax.errorbar(m, i, xerr=e, fmt="o", ms=4, color=C["qwen_t"], lw=0.9)
    ax.axvline(base, color=C["neutral"], lw=1.2)
    ax.text(base + 0.003, -0.75, "outside signals", color=C["ink2"], fontsize=6.8, ha="left", va="bottom")
    ax.set_ylim(len(meths) - 0.5, -1.0)
    ax.axvline(0.5, ls="--", lw=0.8, color=C["ink2"])
    ax.set_yticks(range(len(meths)), [l for _, l in meths])
    ax.set_xlim(0.48, 0.72); ax.set_xlabel("Within-question AUROC")
    ax.set_title("(a) Every probe type finds it", loc="left"); xgrid(ax)
    # (b) layer profile
    ax = axs[1]
    layers = [("L14@B", 14), ("L22@B", 22), ("L31@B", 31)]
    for mode, mlab in MODES:
        ys = [V[mode]["targets"]["correctness"]["layer_profile"][k]["within_question_auroc"] for k, _ in layers]
        xs = [l for _, l in layers]
        ax.plot(xs, [y["mean"] for y in ys], "-o", ms=4, color=C[mode], label=mlab)
        ax.fill_between(xs, [y["lo"] for y in ys], [y["hi"] for y in ys], color=C[mode], alpha=0.12)
    ax.axhline(0.5, ls="--", lw=0.8, color=C["ink2"])
    ax.set_xticks([14, 22, 31], ["14", "22", "31"]); ax.set_xlim(11, 34)
    ax.set_xlabel("Layer (of 36)"); ax.set_ylabel("Within-question AUROC")
    ax.set_ylim(0.45, 0.72); ax.legend(loc="upper left", fontsize=6.8, handlelength=1.5)
    ax.set_title("(b) Middle layers", loc="left"); ygrid(ax)
    # (c) when: reading vs after reasoning, same probe method; plus new questions
    S = load("expb_probe_suite.json")["results"]
    D = load("expb_frozen_dev_check.json")
    ax = axs[2]
    pts = [("after\nreading", S["qwen_t (i) correctness @R"]["logistic"]["within_question_auroc"],
            S["qwen_t (i) correctness @R"]["readout_baseline"]["within_question_auroc"]),
           ("after\nreasoning", S["qwen_t (i) correctness @B"]["logistic"]["within_question_auroc"],
            S["qwen_t (i) correctness @B"]["readout_baseline"]["within_question_auroc"])]
    dq = dev_numbers(D)
    if dq:
        pts.append(("new\nquestions", dq[0], dq[1]))
    for i, (lab, pr, bs) in enumerate(pts):
        for j, (d, col) in enumerate([(bs, C["neutral"]), (pr, C["qwen_t"])]):
            x = i + (j - 0.5) * 0.36
            m, e = err(d)
            ax.bar(x, m, 0.33, color=col); ax.errorbar(x, m, yerr=e, color=C["ink"], lw=0.8)
    ax.axhline(0.5, ls="--", lw=0.8, color=C["ink2"])
    ax.set_xticks(range(len(pts)), [p[0] for p in pts], fontsize=7)
    ax.set_ylim(0.4, 0.8); ax.set_title("(c) Timing and new questions", loc="left"); ygrid(ax)
    ax.set_ylabel("Within-question AUROC")
    ax.legend([Patch(color=C["neutral"]), Patch(color=C["qwen_t"])], ["outside signals", "probe"],
              loc="upper left", fontsize=6.8, ncol=2, columnspacing=0.8, handlelength=1.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_probe_robustness")


def dev_numbers(D):
    """(probe, baseline) within-question AUROC on the development split, thinking on, frozen models."""
    r = D["modes"]["qwen_t"]["dev_rows_auroc"]
    return r["probe"]["within_question_auroc"], r["output+peer baseline"]["within_question_auroc"]


RULES = [("a_round0", "Plurality of original answers", C["light"]),
         ("b_finals", "Plurality of revised answers (debate)", C["neutral"]),
         ("f_conf_vote", "Plurality weighted by stated confidence", C["neutral"]),
         ("c_answer_level:baseline_correctness", "Output signals pick the answer", C["neutral"]),
         ("gate_fixed", "Probe gate: fixed threshold", C["light"]),
         ("e_gate:probe_correctness", "Probe gate: above the panel median", C["qwen_t"]),
         ("c_answer_level:probe_correctness", "Probe picks the answer", C["qwen_t"])]


def panel_rows(mode="qwen_t"):
    P = V[mode]["panels"]["debate"]["accuracy"]
    G = load("expb_gate_sim.json")["results"][mode]["panel_accuracy"]
    rows = []
    for k, lab, col in RULES:
        d = G["probe_gate"] if k == "gate_fixed" else P[k]
        rows.append((lab, d, col))
    return rows, P["g_oracle"]


def panel_rules():
    rows, orc = panel_rows()
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    for i, (lab, d, col) in enumerate(rows):
        m, e = err(d, 100)
        hi = col == C["qwen_t"]
        ax.errorbar(m, i, xerr=e, fmt="o", ms=5.5 if hi else 4.5, color=col if col != C["light"] else C["neutral"],
                    mfc=col if col != C["light"] else "white", lw=1.0)
        ax.text(m, i - 0.3, f"{m:.1f}%", ha="center", va="bottom", fontsize=7,
                color=C["qwen_t"] if hi else C["ink2"], weight="bold" if hi else None)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -1.1)
    ax.axvline(orc["mean"] * 100, ls=":", color=C["ink2"], lw=1)
    ax.text(orc["mean"] * 100 - 0.6, -0.95, f"right answer is somewhere\nin the panel ({100*orc['mean']:.0f}%)",
            ha="right", va="top", fontsize=6.8, color=C["ink2"])
    ax.set_xlim(28, 72); ax.set_xlabel("Panel accuracy on disputed questions (%)")
    xgrid(ax)
    fig.tight_layout()
    save(fig, "fig_panel_rules")


if __name__ == "__main__":
    probe_signal(); probe_robustness(); panel_rules()
