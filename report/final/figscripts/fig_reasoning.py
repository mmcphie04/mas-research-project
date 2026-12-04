"""Figures for Results 4.6 (Study 4: debate among Qwen3-8B agents with thinking on and off).

fig_reasoning_revisions  share of agents whose revision is helpful or harmful, by mode and condition
fig_reasoning_curves     answer-prediction curves over thinking traces; the peer-order effect

Sources: expb_results.json (summary counts, order effect), expb_panel_effect.json (rates, curve intervals).
"""
from matplotlib.lines import Line2D
from style import C, WIDE, err, load, panel_label, plt, save, tint, ygrid

ARMS = [("debate", "Debate"), ("dissent", "Dissent"), ("anon", "Anonymized"), ("alone", "Alone")]
MODES = [("qwen_nt", "Thinking off"), ("qwen_t", "Thinking on")]


def revisions():
    rates, summ = load("expb_panel_effect.json")["agent_rates"], load("expb_results.json")["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for k, (ax, (mode, mlab)) in enumerate(zip(axes, MODES)):
        for i, (arm, _) in enumerate(ARMS):
            col = C["alone"] if arm == "alone" else C["peer"]
            hp, hm = rates[f"{mode} {arm}"]["helpful"], rates[f"{mode} {arm}"]["harmful"]
            m, e = err(hp, 100)
            ax.bar(i, m, width=0.66, color=col, lw=0)
            ax.errorbar([i], [m], yerr=e, color=C["ink"], elinewidth=0.8, capsize=0, ls="none")
            m, e = err(hm, 100)
            ax.bar(i, -m, width=0.66, color=tint(col, 0.55), lw=0, hatch="////", edgecolor=col)
            ax.errorbar([i], [-m], yerr=[e[1], e[0]], color=C["ink"], elinewidth=0.8, capsize=0, ls="none")
            s = summ[f"{mode} {arm}"]
            ax.text(i, 100 * hp["hi"] + 0.8, str(s["helpful"]), ha="center", va="bottom", fontsize=7.2)
            ax.text(i, -100 * hm["hi"] - 0.8, str(s["harmful"]), ha="center", va="top", fontsize=7.2)
        ax.axhline(0, color=C["ink"], lw=0.8)
        ax.set_xticks(range(len(ARMS)), [lab for _, lab in ARMS])
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"({'ab'[k]}) {mlab}", loc="left")
        ygrid(ax)
    axes[0].set_ylim(-17, 26)
    axes[0].set_yticks([-15, -10, -5, 0, 5, 10, 15, 20, 25], ["15", "10", "5", "0", "5", "10", "15", "20", "25"])
    axes[0].set_ylabel("Agents (%)\n← harmful   helpful →")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C["peer"], label="read the other two agents"),
                        plt.Rectangle((0, 0), 1, 1, color=C["alone"], label="reconsider alone"),
                        plt.Rectangle((0, 0), 1, 1, fc=tint(C["ink2"], 0.55), ec=C["ink2"], hatch="////", lw=0,
                                      label="harmful (hatched)")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.2, borderaxespad=0)
    save(fig, "fig_reasoning_revisions", WIDE)


def curves():
    cv = load("expb_panel_effect.json")["thinking_curve_intervals"]
    oe = load("expb_results.json")["order_effect"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.8), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.4})
    for arm, col in (("debate", C["peer"]), ("alone", C["alone"])):
        for kind, ls in (("changed", "-"), ("unchanged", (0, (4, 2)))):
            d = cv[f"qwen_t {arm} {kind}"]
            x, ys = d["fractions"], d["p_final_answer"]
            a1.fill_between(x, [100 * y["lo"] for y in ys], [100 * y["hi"] for y in ys], color=col, alpha=0.13, lw=0)
            a1.plot(x, [100 * y["mean"] for y in ys], color=col, ls=ls, marker="o", ms=3.5,
                    mfc=col if kind == "changed" else "white", mec=col)
    a1.set_xticks([0, 25, 50, 75, 100])
    a1.set_xlabel("Share of the thinking trace written (%)")
    a1.set_ylabel("Readout probability on the\nagent's final answer (%)")
    a1.set_title("(a) When is the answer decided?", loc="left", pad=34)
    a1.set_ylim(0, 102)
    ygrid(a1)
    a1.legend(handles=[Line2D([], [], color=C["peer"], marker="o", ms=3.5, label="Debate, changed"),
                       Line2D([], [], color=C["peer"], ls=(0, (4, 2)), marker="o", mfc="white", ms=3.5, label="Debate, kept"),
                       Line2D([], [], color=C["alone"], marker="o", ms=3.5, label="Alone, changed"),
                       Line2D([], [], color=C["alone"], ls=(0, (4, 2)), marker="o", mfc="white", ms=3.5, label="Alone, kept")],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=0.8, handlelength=2.0, fontsize=7.2)
    arms = [("debate", "o", "Debate"), ("dissent", "D", "Dissent"), ("anon", "^", "Anonymized, shuffled")]
    for gi, (mode, _) in enumerate(MODES):
        for j, (arm, mk, _) in enumerate(arms):
            d, x = oe[f"{mode} {arm}"], gi + (j - 1) * 0.22
            m, e = err(d, 100)
            a2.errorbar([x], [m], yerr=e, color=C["peer"], marker=mk, mec="white", mew=0.8, ms=6, elinewidth=0.9,
                        capsize=0, ls="none")
    a2.axhline(50, color=C["neutral"], lw=0.9, ls="--")
    a2.text(1.45, 50.5, "no order\npreference", fontsize=7, color=C["ink2"], va="bottom", ha="right", linespacing=1.0)
    a2.set_xticks([0, 1], [lab for _, lab in MODES])
    a2.tick_params(axis="x", length=0)
    a2.set_xlim(-0.5, 1.5)
    a2.set_ylim(40, 75)
    a2.set_ylabel("Changed agents taking the\nlast-shown peer's answer (%)")
    a2.set_title("(b) Which peer's answer is adopted?", loc="left", pad=40)
    ygrid(a2)
    a2.legend(handles=[Line2D([], [], color=C["peer"], marker=mk, ls="none", ms=6, label=lab) for _, mk, lab in arms],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, handletextpad=0.3, fontsize=7.2)
    save(fig, "fig_reasoning_curves", WIDE)


if __name__ == "__main__":
    revisions(); curves()
