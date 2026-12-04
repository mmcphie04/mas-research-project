"""Figures for Results 4.1-4.3 (Gemma-3-12B studies).

fig_voting_curve       voting accuracy, coverage and the independent-errors prediction vs number of answers
fig_compute            debate vs independent voting at measured compute
fig_revisions          helpful vs harmful revisions; unanimous wrong answers before and after debate
fig_commitment_order   answer-prediction curves (debate vs reconsideration) and the peer-order effect
fig_confidence_auroc   ordinary vs within-question AUROC of output signals
fig_gemma_gate         revision gates on output features vs simple rules and a perfect gate
fig_gemma_probe        the Gemma activation probe tracks agreement after debate

Sources (copied from the analysis branch into ../data): main250 primary/exploratory/selection_signals,
commit-curves curves.csv + analysis, revision_gate feasibility, val12b shifts, exposure summary.
"""
from matplotlib.lines import Line2D
from style import C, NARROW, WIDE, err, load, load_csv, panel_label, plt, save, tint, xgrid, ygrid

ARMS = {"debate3": ("debate", "Debate, 3 agents"), "structured3": ("structured", "Structured, 3 agents"),
        "debate5": ("debate", "Debate, 5 agents"), "structured5": ("structured", "Structured, 5 agents")}


def voting_curve():
    ex = load("exploratory.json")
    cov = ex["1_coverage_vs_selection"]["pool"]
    vc = ex["3_correlated_errors"]["voting_curve_vs_independent"]
    icc = ex["3_correlated_errors"]["icc_correctness"]
    neff = ex["3_correlated_errors"]["n_eff"]["10"]
    ks = list(range(3, 11))
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    spec = [("At least one of the k answers is correct", C["ink2"], "-", [cov[str(k)]["coverage"] for k in ks]),
            ("Plurality vote is correct, if errors were independent", C["independent"], (0, (4, 2)),
             [vc[str(k)]["predicted_independent"] for k in ks]),
            ("Plurality vote is correct (observed)", C["independent"], "-", [vc[str(k)]["observed"] for k in ks])]
    handles = []
    for lab, col, ls, vals in spec:
        hollow = ls != "-"
        ax.fill_between(ks, [100 * v["lo"] for v in vals], [100 * v["hi"] for v in vals], color=col, alpha=0.13, lw=0)
        ax.plot(ks, [100 * v["mean"] for v in vals], color=col, ls=ls, marker="o", ms=4,
                mfc="white" if hollow else col, mec=col, mew=1.2)
        handles.append(Line2D([], [], color=col, ls=ls, marker="o", ms=4, mfc="white" if hollow else col, label=lab))
    ax.text(10.2, 41, f"Intra-class correlation: {icc['mean']:.2f} [{icc['lo']:.2f}, {icc['hi']:.2f}]\n"
                      f"Effective independent answers at k = 10:\n{neff['n_eff']:.2f} [{neff['lo']:.2f}, {neff['hi']:.2f}]",
            ha="right", va="bottom", fontsize=7.5, color=C["ink2"],
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C["axis"], lw=0.6))
    ax.set_xticks(ks)
    ax.set_xlim(2.7, 10.3)
    ax.set_ylim(39, 100)
    ax.set_xlabel("Number of independent answers (k)")
    ax.set_ylabel("Share of questions (%)")
    cv = [100 * cov[str(k)]["coverage"]["mean"] for k in ks]
    ob = [100 * vc[str(k)]["observed"]["mean"] for k in ks]
    ax.annotate("", xy=(10, ob[-1] + 0.6), xytext=(10, cv[-1] - 0.6),
                arrowprops=dict(arrowstyle="<->", color=C["ink2"], lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(9.85, (cv[-1] + ob[-1]) / 2, "correct answer\npresent but\noutvoted", ha="right", va="center",
            fontsize=7, color=C["ink2"], linespacing=1.0)
    ygrid(ax)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=1, borderaxespad=0)
    save(fig, "fig_voting_curve", 4.2)


def compute():
    pr, ex = load("primary.json"), load("exploratory.json")
    cost = pr["cost"]
    per_r0 = cost["round0_stage_s_total"] / cost["conditions"]["pool"]["responses"]
    ind = [(k, k * per_r0, pr["independent_curve"][str(k)]) for k in range(3, 11)]
    fig, ax = plt.subplots(figsize=(WIDE, 3.0))
    xs = [r[1] for r in ind]
    ys = [100 * r[2]["mean"] for r in ind]
    lo = [100 * r[2]["ci95"][0] for r in ind]
    hi = [100 * r[2]["ci95"][1] for r in ind]
    ax.fill_between(xs, lo, hi, color=C["independent"], alpha=0.13, lw=0)
    ax.plot(xs, ys, color=C["independent"], marker="o", ms=4.5, zorder=3)
    for k, x, y in zip([r[0] for r in ind], xs, ys):
        if k in (3, 10):
            ax.annotate(f"k = {k}", (x, y), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7, color=C["independent"])
    place = {"debate3": ("hi", -4, 0, "right", "top"), "structured3": ("lo", 0, -3, "center", "top"),
             "debate5": ("mid", 6, 0, "left", "center"), "structured5": ("hi", 0, 3, "center", "bottom")}
    for cond, (concept, lab) in ARMS.items():
        cc = cost["conditions"][cond]
        k = pr["revision_events"][cond]["k"]
        sec = k * per_r0 + k * (cc["generation_s"] + cc["extraction_s"]) / cc["revisions"]
        acc = ex["1_coverage_vs_selection"]["debate"][cond]["plurality_after"]
        m, e = err(acc, 100)
        ax.errorbar([sec], [m], yerr=e, color=C[concept], marker="o" if k == 3 else "s", ms=7, elinewidth=1.2,
                    capsize=0, ls="none", mec="white", mew=1.0, zorder=4)
        anchor, dx, dy, ha, va = place[cond]
        ya = {"hi": 100 * acc["hi"], "lo": 100 * acc["lo"], "mid": m}[anchor]
        ax.annotate(lab, (sec, ya), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7.5,
                    color=C["ink"])
    ax.set_xlim(10, 90)
    ax.set_ylim(54, 77.5)
    ax.set_xlabel("Measured GPU-seconds per question")
    ax.set_ylabel("Panel accuracy (%)")
    ygrid(ax)
    handles = [Line2D([], [], color=C["independent"], marker="o", ms=4.5, label="Independent answers, plurality vote"),
               Line2D([], [], color=C["debate"], marker="o", ls="none", ms=6, label="Debate"),
               Line2D([], [], color=C["structured"], marker="o", ls="none", ms=6, label="Structured debate"),
               Line2D([], [], color=C["ink2"], marker="o", ls="none", mfc="white", ms=6, label="3 agents"),
               Line2D([], [], color=C["ink2"], marker="s", ls="none", mfc="white", ms=6, label="5 agents")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, -0.02), ncol=3, columnspacing=1.2)
    save(fig, "fig_compute", WIDE)


def revisions():
    pr = load("primary.json")["revision_events"]
    ex = load("exploratory.json")["4_consensus"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.9), gridspec_kw={"wspace": 0.42})
    xpos = {"debate3": 0, "structured3": 1, "debate5": 2.5, "structured5": 3.5}
    for cond, (concept, _) in ARMS.items():
        a, i = pr[cond]["per_agent"], xpos[cond]
        a1.bar(i, a["helpful"], width=0.7, color=C[concept], lw=0)
        a1.bar(i, -a["harmful"], width=0.7, color=tint(C[concept], 0.55), lw=0, hatch="////", edgecolor=C[concept])
        a1.text(i, a["helpful"] + 2, str(a["helpful"]), ha="center", va="bottom", fontsize=7.5)
        a1.text(i, -a["harmful"] - 2, str(a["harmful"]), ha="center", va="top", fontsize=7.5)
    a1.axhline(0, color=C["ink"], lw=0.8)
    a1.set_ylim(-118, 118)
    a1.set_yticks([-80, -40, 0, 40, 80], ["80", "40", "0", "40", "80"])
    a1.set_ylabel("Revised answers (count)")
    a1.text(-0.55, 116, "Helpful: wrong → right", va="top", fontsize=7.5, color=C["ink2"])
    a1.text(-0.55, -116, "Harmful: right → wrong", va="bottom", fontsize=7.5, color=C["ink2"])
    panel_label(a1, "(a)", x=-0.12)
    ygrid(a1)
    for cond, (concept, _) in ARMS.items():
        e, i = ex[cond], xpos[cond]
        b, af, ch = e["wrong_unanimity_before"], e["wrong_unanimity_after"], e["change"]
        a2.plot([i - 0.18, i + 0.18], [100 * b["mean"], 100 * af["mean"]], color=C["axis"], lw=1, zorder=1)
        m, er = err(b, 100)
        a2.errorbar([i - 0.18], [m], yerr=er, color=C["neutral"], marker="o", mfc="white", mew=1.2, ms=5,
                    elinewidth=0.9, capsize=0)
        m, er = err(af, 100)
        a2.errorbar([i + 0.18], [m], yerr=er, color=C[concept], marker="o", mec="white", mew=1.0, ms=6,
                    elinewidth=0.9, capsize=0)
        if ch["lo"] > 0 or ch["hi"] < 0:
            a2.text(i, 100 * max(b["hi"], af["hi"]) + 2, f"{100 * ch['mean']:+.1f} pts", ha="center", va="bottom",
                    fontsize=7.2, color=C["ink2"])
    a2.set_xlim(-0.6, 4.1)
    a2.set_ylim(0, 30)
    a2.set_ylabel("Questions with a unanimous\nwrong answer (%)")
    panel_label(a2, "(b)", x=-0.16)
    ygrid(a2)
    for ax in (a1, a2):
        ax.set_xticks([0.5, 3.0], ["3 agents", "5 agents"])
        ax.tick_params(axis="x", length=0)
    a1.set_xlim(-0.6, 4.1)
    a2.legend(handles=[Line2D([], [], color=C["neutral"], marker="o", mfc="white", ls="none", ms=5, label="before revision"),
                       Line2D([], [], color=C["ink2"], marker="o", ls="none", ms=6, label="after revision")],
              loc="upper left", handletextpad=0.3)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C["debate"], label="Debate"),
                        plt.Rectangle((0, 0), 1, 1, color=C["structured"], label="Structured debate"),
                        plt.Rectangle((0, 0), 1, 1, fc=tint(C["ink2"], 0.55), ec=C["ink2"], hatch="////", lw=0,
                                      label="Harmful (hatched)")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.2, borderaxespad=0)
    save(fig, "fig_revisions", WIDE)


def commitment_order():
    rows = [r for r in load_csv("curves.csv")
            if r["pool"] == "pooled" and r["metric"] == "is_eventual" and r["variant"] == "standard"]
    gap = load("curves_analysis.json")["paired_debate_minus_self_changed_is_eventual"]["0.0"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.9), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.38})
    for cond in ("debate", "self_reconsider"):
        for sub in ("changed", "unchanged"):
            rs = sorted((r for r in rows if r["condition"] == cond and r["subset"] == sub), key=lambda r: float(r["fraction"]))
            col = C["debate"] if cond == "debate" else C["reconsideration"]
            x = [100 * float(r["fraction"]) for r in rs]
            a1.fill_between(x, [100 * float(r["lo"]) for r in rs], [100 * float(r["hi"]) for r in rs], color=col,
                            alpha=0.13, lw=0)
            a1.plot(x, [100 * float(r["est"]) for r in rs], color=col, ls="-" if sub == "changed" else (0, (4, 2)),
                    marker="o", mfc=col if sub == "changed" else "white", mec=col, mew=1.1, ms=4)
    a1.text(98, 4, f"Changed answers at 0%:\ndebate − reconsideration\n= +{gap['mean_diff']:.2f} "
                   f"[{gap['lo']:.2f}, {gap['hi']:.2f}]", fontsize=7.2, color=C["ink2"], ha="right", va="bottom")
    a1.set_xticks([0, 10, 25, 50, 75, 100])
    a1.set_xlim(-4, 103)
    a1.set_ylim(0, 102)
    a1.set_xlabel("Share of the revision written (%)")
    a1.set_ylabel("Forced answer already equals\nthe final answer (%)")
    a1.set_title("(a) Timing of the decision to change", loc="left", pad=34)
    ygrid(a1)
    a1.legend(handles=[Line2D([], [], color=C["debate"], marker="o", ms=4, label="Debate, changed"),
                       Line2D([], [], color=C["debate"], ls=(0, (4, 2)), marker="o", mfc="white", ms=4, label="Debate, unchanged"),
                       Line2D([], [], color=C["reconsideration"], marker="o", ms=4, label="Reconsideration, changed"),
                       Line2D([], [], color=C["reconsideration"], ls=(0, (4, 2)), marker="o", mfc="white", ms=4,
                              label="Reconsideration, unchanged")],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=0.8, handlelength=2.0, fontsize=7.2)
    e = load("exposure_summary.json")["echo_check"]
    w = 0.34
    for i, p in enumerate(("val", "pilot")):
        d = e[p]
        for off, key, fc, hatch in ((-w / 2 - 0.01, "final_stated_answer_is_last_shown_peer", C["debate"], None),
                                    (w / 2 + 0.01, "final_stated_answer_is_first_shown_peer", tint(C["debate"], 0.55), "////")):
            a2.bar(i + off, d[key], width=w, color=fc, lw=0, hatch=hatch, edgecolor=C["debate"] if hatch else None)
            a2.text(i + off, d[key] + 1.5, str(d[key]), ha="center", va="bottom", fontsize=7.5)
    a2.set_xticks([0, 1], [f"{lab}\n({e[p]['revisions_with_two_different_peer_answers']} revisions)"
                           for p, lab in (("val", "Validation"), ("pilot", "Pilot"))])
    a2.tick_params(axis="x", length=0)
    a2.set_ylim(0, 105)
    a2.set_ylabel("Changed answers (count)")
    a2.set_title("(b) Adopted answer by peer order", loc="left", pad=34)
    ygrid(a2)
    a2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C["debate"], label="adopted the answer of the peer shown last"),
                       plt.Rectangle((0, 0), 1, 1, fc=tint(C["debate"], 0.55), ec=C["debate"], hatch="////", lw=0,
                                     label="adopted the answer of the peer shown first")],
              loc="lower center", bbox_to_anchor=(0.45, 1.02), handlelength=1.2, fontsize=7.2)
    save(fig, "fig_commitment_order", WIDE)


SIGNALS = [("ii_response_logprob_mean", "(a) Mean log-probability\nof the response's tokens"),
           ("iii_verbalized_confidence", "(b) Stated confidence\n(0–100)"),
           ("iv_peer_exposure", "(c) Readout probability of\nthe answer after reading peers")]
SETS = [("pool first 10", "independent", "10 independent answers"), ("debate3 post-debate", "debate", "Debate, 3 agents"),
        ("structured3 post-debate", "structured", "Structured, 3 agents"), ("debate5 post-debate", "debate", "Debate, 5 agents"),
        ("structured5 post-debate", "structured", "Structured, 5 agents")]


def confidence_auroc():
    wq = load("selection_signals.json")["within_question"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (sk, title) in zip(axes, SIGNALS):
        for row, (setk, concept, _) in enumerate(SETS):
            if sk not in wq[setk]:
                continue
            d = wq[setk][sk]
            o, w = d["ordinary_auroc_all_states"], d["within_question"]
            y = len(SETS) - 1 - row
            col = C[concept]
            ax.plot([o["mean"], w["mean"]], [y + 0.14, y - 0.14], color=tint(col, 0.5), lw=1, zorder=1)
            ax.plot([o["lo"], o["hi"]], [y + 0.14] * 2, color=col, lw=0.9)
            ax.plot([w["lo"], w["hi"]], [y - 0.14] * 2, color=col, lw=0.9)
            ax.plot(o["mean"], y + 0.14, "o", ms=5, mfc="white", mec=col, mew=1.3, zorder=3)
            ax.plot(w["mean"], y - 0.14, "o", ms=5, color=col, mec="white", mew=0.8, zorder=3)
        ax.axvline(0.5, color=C["ink2"], ls=(0, (3, 2)), lw=0.8, zorder=0)
        ax.set_xlim(0.35, 0.92)
        ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        xgrid(ax)
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(SETS)), [s[2] for s in SETS][::-1])
    axes[1].set_xlabel("AUROC for the correctness of the answer (0.5 = chance)")
    fig.legend(handles=[Line2D([], [], color=C["ink2"], marker="o", mfc="white", ls="none", ms=5,
                               label="ordinary AUROC (pooled over questions)"),
                        Line2D([], [], color=C["ink2"], marker="o", ls="none", ms=5, label="within-question AUROC")],
               loc="upper center", bbox_to_anchor=(0.55, -0.02), ncol=2, borderaxespad=0)
    save(fig, "fig_confidence_auroc", WIDE)


def gemma_gate():
    g = load("gate_feasibility.json")
    sim = g["simulation"]["all panels"]
    auc = {m: g["models"][m]["auroc"] for m in ("logistic", "boosted_tree")}
    rows = [("reject_all", "Reject every revision", "neutral", False),
            ("a_new_is_peer_majority", "Accept if new answer = peer majority", "neutral", False),
            ("b_conviction_reject_if_conf_before_ge_90", "Conviction: reject if confidence before ≥ 90", "neutral", False),
            ("c_mad_conformist_keep_if_old_is_prev_majority", "Keep old answer if it was the majority", "neutral", False),
            ("logistic", f"Logistic gate on output features (AUROC {auc['logistic']['mean']:.2f})", "qwen_nt", False),
            ("boosted_tree", f"Boosted-tree gate (AUROC {auc['boosted_tree']['mean']:.2f})", "qwen_nt", False),
            ("perfect", "Perfect gate (oracle)", "qwen_nt", True)]
    fig, ax = plt.subplots(figsize=(WIDE, 2.5))
    for i, (key, lab, concept, hollow) in enumerate(rows):
        d = sim[key]["panel_minus_accept_all"]
        y = len(rows) - 1 - i
        col = C[concept]
        ax.plot([100 * d["lo"], 100 * d["hi"]], [y, y], color=col, lw=1.2)
        ax.plot(100 * d["mean"], y, "o", ms=6, color=col, mfc="white" if hollow else col,
                mec=col if hollow else "white", mew=1.3 if hollow else 1.0, zorder=3)
        ax.text(100 * d["hi"] + 0.3, y, f"{100 * d['mean']:+.1f}", va="center", fontsize=7.5, color=C["ink2"])
    ax.axvline(0, color=C["ink"], lw=0.8)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows][::-1])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-3, 14)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Change in panel accuracy vs. accepting all revisions (points)")
    xgrid(ax)
    save(fig, "fig_gemma_gate", WIDE)


def gemma_probe():
    s = load("shifts.json")["activation_validation"]
    deb = s["debate"]
    groups = [("unanimous", "Unanimous"), ("two_one", "Two against one")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.6), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.5})
    for gi, (g, _) in enumerate(groups):
        for off, right in ((-0.2, True), (0.2, False)):
            d = deb[f"{g}|unchanged|{'first_right' if right else 'first_wrong'}"]
            x = gi + off
            a1.plot([x, x], d["ci95"], color=C["debate"], lw=1.0)
            a1.plot(x, d["mean"], "o", ms=6, color=C["debate"], mfc=C["debate"] if right else "white",
                    mec="white" if right else C["debate"], mew=1.0 if right else 1.3, zorder=3)
            a1.annotate(f"n={d['n']}", (x, d["ci95"][0]), xytext=(0, -3), textcoords="offset points", ha="center",
                        va="top", fontsize=7, color=C["ink2"])
    a1.axhline(0, color=C["ink"], lw=0.8)
    a1.set_xticks(range(2), [lab for _, lab in groups])
    a1.tick_params(axis="x", length=0)
    a1.set_xlim(-0.5, 2.0)
    a1.set_ylim(-1.3, 1.0)
    a1.set_ylabel("Change in probe score (log-odds\nof correct), after − before debate")
    a1.set_xlabel("Agreement in the panel before debate")
    a1.set_title("(a) Agents who kept their answer", loc="left")
    a1.legend(handles=[Line2D([], [], color=C["debate"], marker="o", ls="none", ms=6, label="kept a right answer"),
                       Line2D([], [], color=C["debate"], marker="o", mfc="white", ls="none", ms=6, label="kept a wrong answer")],
              loc="upper right", handletextpad=0.3, fontsize=7.2)
    ygrid(a1)
    dmu = {c: s[c]["disputed_minus_unanimous"] for c in ("debate", "self_reconsider", "independent")}
    ctrl = [("debate", "Debate", "debate"), ("self_reconsider", "Recon-\nsideration", "reconsideration"),
            ("independent", "Fresh\nsample", "independent")]
    for i, (c, _, concept) in enumerate(ctrl):
        d = dmu[c]
        a2.plot([i, i], d["ci95"], color=C[concept], lw=1.0)
        a2.plot(i, d["value"], "o", ms=6, color=C[concept], mec="white", mew=1.0, zorder=3)
    a2.axhline(0, color=C["ink"], lw=0.8)
    a2.set_xticks(range(3), [c[1] for c in ctrl])
    a2.tick_params(axis="x", length=0)
    a2.set_xlim(-0.5, 2.5)
    a2.set_ylim(-1.5, 0.5)
    a2.set_ylabel("Mean score change, disputed\nminus unanimous panels")
    a2.set_title("(b) All agents, by condition", loc="left")
    ygrid(a2)
    save(fig, "fig_gemma_probe", WIDE)


if __name__ == "__main__":
    voting_curve(); compute(); revisions(); commitment_order(); confidence_auroc(); gemma_gate(); gemma_probe()
