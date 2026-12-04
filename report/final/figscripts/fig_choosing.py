"""Figures for Results 4.5 (Study 3: choosing among candidate answers).

fig_choosing     gains of each chooser arm over its pool's vote (P1) and over self-voting at equal compute (P2)
fig_recognize    recognize (chooser accuracy) vs produce (the chooser's own single-answer accuracy), P3
fig_recovery     headroom, recovery and damage of each chooser arm relative to its pool's vote
fig_frontier     accuracy vs measured GPU-seconds: self-voting curves, chooser arms, adaptive choosing

Sources: expa_results.json, expa_followup_qt10.json, expa_adaptive.json.
"""
from matplotlib.lines import Line2D
from style import C, WIDE, err, load, panel_label, plt, save, tint, xgrid, ygrid

ARMS = {
    "A1_qt5": ("qwen_t", "own", "Self-choice: Qwen-think (5)"),
    "A1_qnt5": ("qwen_nt", "own", "Self-choice: Qwen (5)"),
    "A1_qnt10": ("qwen_nt", "own", "Self-choice: Qwen (10)"),
    "A1_g5": ("gemma", "own", "Self-choice: Gemma (5)"),
    "A1_g10": ("gemma", "own", "Self-choice: Gemma (10)"),
    "A2_5": ("qwen_t", "other", "Qwen-think picks among 5 Qwen"),
    "A2_10": ("qwen_t", "other", "Qwen-think picks among 10 Qwen"),
    "A3": ("qwen_t", "mixed", "Qwen-think picks among 5 Gemma + 5 Qwen"),
}
QT10 = "Self-choice: Qwen-think (10)"
MODE = {"gemma": "Gemma", "qwen_nt": "Qwen", "qwen_t": "Qwen-think"}
ORDER = ["A2_10", "A2_5", "A3", "A1_qt5", "A1_qnt5", "A1_qnt10", "A1_g5", "A1_g10"]


def choosing():
    h = load("expa_results.json")["heldout"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 3.4), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, key, title in ((a1, "P1_minus_pool_plurality", "(a) vs. the pool's vote"),
                           (a2, "P2_minus_sc_matched_seconds", "(b) vs. self-voting, equal GPU time")):
        for y, arm in enumerate(ORDER):
            d, col, hollow = h[arm][key], C[ARMS[arm][0]], ARMS[arm][1] == "own"
            m, e = err(d, 100)
            ax.errorbar([m], [y], xerr=e, color=col, marker="o", mfc="white" if hollow else col, mec=col, mew=1.3,
                        ms=5.5, elinewidth=1.0, capsize=0, ls="none")
        ax.axvline(0, color=C["ink"], lw=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Accuracy gain (points)")
        ax.set_xlim(-6.5, 6.5)
        ax.set_xticks([-5, 0, 5])
        xgrid(ax)
    a1.set_yticks(range(len(ORDER)), [ARMS[a][2] for a in ORDER])
    a1.invert_yaxis()
    handles = [Line2D([], [], color=C[m], marker="o", ls="none", ms=5.5, label=f"chooser: {MODE[m]}")
               for m in ("qwen_t", "qwen_nt", "gemma")]
    handles.append(Line2D([], [], color=C["ink2"], marker="o", mfc="white", ls="none", ms=5.5,
                          label="hollow: chooses among its own answers"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.0), ncol=2, handletextpad=0.2,
               columnspacing=0.9, fontsize=7.2)
    save(fig, "fig_choosing", WIDE)


def recognize():
    h = load("expa_results.json")["heldout"]
    q10 = load("expa_followup_qt10.json")["heldout"]["P3_gap"]
    rows = [(ARMS[a][2], h[a]["P3_gap"], ARMS[a][0]) for a in ["A1_qt5"]] + [(QT10, q10, "qwen_t")] + \
           [(ARMS[a][2], h[a]["P3_gap"], ARMS[a][0]) for a in ["A2_5", "A2_10", "A3", "A1_qnt5", "A1_qnt10", "A1_g5", "A1_g10"]]
    fig, ax = plt.subplots(figsize=(WIDE, 3.9))
    w = 0.36
    for i, (lab, p, mode) in enumerate(rows):
        col = C[mode]
        for y, d, fc, hatch in ((i - w / 2 - 0.01, p["chooser_accuracy"], col, None),
                                (i + w / 2 + 0.01, p["own_single_accuracy"], tint(col, 0.6), "////")):
            m, e = err(d, 100)
            ax.barh(y, m, height=w, color=fc, lw=0, hatch=hatch, edgecolor=col if hatch else None)
            ax.errorbar([m], [y], xerr=e, color=C["ink"], elinewidth=0.8, capsize=0, ls="none")
        dif = p["difference"]
        sig = dif["lo"] > 0 or dif["hi"] < 0
        ax.text(83, i, f"{100 * dif['mean']:+.1f} [{100 * dif['lo']:+.1f}, {100 * dif['hi']:+.1f}]", va="center",
                fontsize=7.5, color=C["ink"] if sig else C["ink2"], fontweight="bold" if sig else "normal")
    ax.text(83, -0.9, "difference (points)", fontsize=7.5, color=C["ink2"], va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Accuracy (%), on questions with both a right and a wrong candidate")
    xgrid(ax)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C["ink2"], label="recognize: the chooser picks the right candidate"),
                       plt.Rectangle((0, 0), 1, 1, fc=tint(C["ink2"], 0.6), ec=C["ink2"], hatch="////", lw=0,
                                     label="produce: the chooser model's own single answer is right")],
              loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=1, handlelength=1.2)
    save(fig, "fig_recognize", WIDE)


def recovery():
    h = load("expa_results.json")["heldout"]
    q10 = load("expa_followup_qt10.json")["heldout"]["decomposition"]
    rows = [(ARMS[a][2], h[a]["decomposition"], ARMS[a][0]) for a in ["A2_10", "A2_5", "A3", "A1_qt5"]] + \
           [(QT10, q10, "qwen_t")] + [(ARMS[a][2], h[a]["decomposition"], ARMS[a][0])
                                      for a in ["A1_qnt5", "A1_qnt10", "A1_g5", "A1_g10"]]
    fig, ax = plt.subplots(figsize=(WIDE, 3.3))
    for y, (lab, d, mode) in enumerate(rows):
        H, R, L = 100 * d["H_headroom"], 100 * d["R_recovery"], 100 * d["L_damage"]
        col = C[mode]
        ax.barh(y, H, color=C["grid"], height=0.66, zorder=1)
        ax.barh(y, R, color=col, height=0.66, zorder=2)
        ax.barh(y, -L, color=tint(col, 0.55), height=0.66, hatch="////", edgecolor=col, lw=0, zorder=2)
        ax.plot(R - L, y, marker="D", color=C["ink"], ms=3.5, zorder=3)
        ax.text(max(H, 0) + 0.4, y, f"recovers {R / H:.0%} of headroom; damage {L:.1f}%", va="center", fontsize=7.2,
                color=C["ink2"])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color=C["ink"], lw=0.8)
    ax.set_xlim(-10, 34)
    ax.set_xlabel("Share of held-out questions (%)")
    xgrid(ax)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C["grid"], label="headroom: pool vote wrong, right answer in pool"),
                       plt.Rectangle((0, 0), 1, 1, color=C["ink2"], label="recovery: chooser fixes it"),
                       plt.Rectangle((0, 0), 1, 1, fc=tint(C["ink2"], 0.55), ec=C["ink2"], hatch="////", lw=0,
                                     label="damage: chooser breaks a right vote"),
                       Line2D([], [], color=C["ink"], marker="D", ls="none", ms=3.5, label="net change")],
              loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2, handlelength=1.2, fontsize=7.2)
    save(fig, "fig_recovery", WIDE)


def frontier():
    r = load("expa_results.json")
    sc, h = r["self_consistency_heldout"], r["heldout"]
    fu = load("expa_followup_qt10.json")["heldout"]
    ad = load("expa_adaptive.json")["arms"]
    fig, ax = plt.subplots(figsize=(WIDE, 3.9))
    for m in ("gemma", "qwen_nt", "qwen_t"):
        s = sc[m]
        x = [n * s["seconds_per_sample"] for n in s["n"]]
        ax.plot(x, [100 * a for a in s["accuracy"]], color=C[m], lw=1.5, marker=".", ms=5, zorder=2)
        dy = 1.4 if m == "qwen_t" else 0
        ax.text(x[0] / 1.12, 100 * s["accuracy"][0] + dy, f"{MODE[m]} voting\n(1–10 answers)", color=C[m], fontsize=7.2,
                va="center", ha="right", linespacing=1.0)
    # adaptive choosing (A2_10): call the chooser only when the vote margin is below t
    sw = ad["A2_10"]["sweep"]
    ts = sorted(sw, key=int)
    ax.plot([sw[t]["mean_gpu_seconds"] for t in ts], [100 * sw[t]["accuracy"]["mean"] for t in ts], color=C["qwen_t"],
            ls=(0, (2, 1.5)), lw=1.1, marker="o", ms=2.5, alpha=0.8, zorder=2)
    marker = {"own": "o", "other": "s", "mixed": "D"}
    pts = {a: (h[a]["mean_cost"]["seconds"], h[a]["accuracy"], m, pool) for a, (m, pool, _) in ARMS.items()}
    pts["A1_qt10"] = (fu["mean_cost"]["seconds"], fu["accuracy"], "qwen_t", "own")
    for x, acc, m, pool in pts.values():
        mm, e = err(acc, 100)
        ax.errorbar([x], [mm], yerr=e, color=C[m], marker=marker[pool], mfc="white" if pool == "own" else C[m], mec=C[m],
                    mew=1.3, ms=6, elinewidth=0.9, capsize=0, ls="none", zorder=3)
    labels = {**{a: ARMS[a][2] for a in ARMS}, "A1_qt10": QT10}
    right = sorted((a for a in pts if pts[a][2] == "qwen_t"), key=lambda a: -pts[a][1]["mean"])
    place = {a: (11.0, 74.8 - 1.65 * i, "left") for i, a in enumerate(right)}
    place.update({"A1_qnt5": (0.22, 66.4, "right"), "A1_qnt10": (1.15, 66.0, "left"),
                  "A1_g5": (1.55, 58.3, "right"), "A1_g10": (3.9, 58.3, "left")})
    for arm, (x, acc, _m, _p) in pts.items():
        tx, ty, ha = place[arm]
        ax.annotate(labels[arm], (x, 100 * acc["mean"]), xytext=(tx, ty), textcoords="data", fontsize=6.8,
                    color=C["ink2"], ha=ha, va="center",
                    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": C["axis"], "shrinkA": 1, "shrinkB": 4})
    ax.annotate("adaptive: choose only\nwhen the vote is close", (sw["3"]["mean_gpu_seconds"], 100 * sw["3"]["accuracy"]["mean"]),
                xytext=(0.35, 68.6), fontsize=6.8, color=C["qwen_t"], ha="right", va="center",
                arrowprops={"arrowstyle": "-", "lw": 0.5, "color": C["qwen_t"], "shrinkA": 1, "shrinkB": 3})
    ax.set_xscale("log")
    ax.set_xlabel("Measured GPU-seconds per question (log scale)")
    ax.set_ylabel("Held-out accuracy (%)")
    ax.set_xlim(0.02, 70)
    ax.set_ylim(57, 76.5)
    ygrid(ax)
    handles = [Line2D([], [], color=C["ink2"], marker="o", mfc="white", ls="none", ms=6, label="chooses among its own answers"),
               Line2D([], [], color=C["ink2"], marker="s", ls="none", ms=6, label="among Qwen answers"),
               Line2D([], [], color=C["ink2"], marker="D", ls="none", ms=6, label="among 5 Gemma + 5 Qwen answers")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.0), ncol=3, handletextpad=0.3, columnspacing=1.0)
    save(fig, "fig_frontier", WIDE)


if __name__ == "__main__":
    choosing(); recognize(); recovery(); frontier()
