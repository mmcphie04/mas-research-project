"""Figure 1: the four headline results at a glance."""
import csv
from matplotlib.patches import Patch
from style import C, DATA, load, save, ygrid, xgrid, err, plt
from fig_inside import V

fig, ax = plt.subplots(2, 2, figsize=(6.8, 5.5))

# (a) more votes barely help: errors are shared (Gemma-3-12B)
e = load("exploratory.json")
ks = list(range(3, 11))
cov = [100 * e["1_coverage_vs_selection"]["pool"][str(k)]["coverage"]["mean"] for k in ks]
plu = [100 * e["3_correlated_errors"]["voting_curve_vs_independent"][str(k)]["observed"]["mean"] for k in ks]
ind = [100 * e["3_correlated_errors"]["voting_curve_vs_independent"][str(k)]["predicted_independent"]["mean"] for k in ks]
a = ax[0, 0]
a.plot(ks, ind, "--", color=C["neutral"], label="vote, if mistakes were independent")
a.plot(ks, cov, "-o", ms=3, color=C["ink2"], label="right answer among the votes")
a.plot(ks, plu, "-o", ms=3, color=C["gemma"], label="majority vote is right")
a.fill_between(ks, plu, cov, color=C["gemma"], alpha=0.12)
a.text(6.5, 72.5, "right answer present\nbut outvoted", fontsize=7, color=C["gemma"], ha="center")
a.set_ylim(45, 100); a.set_xlabel("Number of answers sampled"); a.set_ylabel("Questions (%)")
a.set_title("(a) Mistakes are shared, so votes plateau", loc="left")
a.legend(fontsize=6.8, loc="lower right"); ygrid(a)

# (b) decisions form while reading
rows = [r for r in csv.DictReader(open(DATA / "curves.csv")) if r["pool"] == "pooled" and r["metric"] == "is_eventual"
        and r["variant"] == "standard" and r["subset"] == "changed"]
b = ax[0, 1]
for cond, col, lab in [("debate", C["peer"], "after reading other agents"), ("self_reconsider", C["alone"], "reconsidering alone")]:
    rr = sorted([r for r in rows if r["condition"] == cond], key=lambda r: float(r["fraction"]))
    x = [100 * float(r["fraction"]) for r in rr]
    b.plot(x, [100 * float(r["est"]) for r in rr], "-o", ms=3, color=col, label=lab)
    b.fill_between(x, [100 * float(r["lo"]) for r in rr], [100 * float(r["hi"]) for r in rr], color=col, alpha=0.15)
b.set_ylim(0, 102); b.set_xlabel("Share of its response written so far (%)")
b.set_ylabel("Already leaning to new answer (%)")
b.set_title("(b) Agents decide while reading", loc="left")
b.legend(fontsize=6.8, loc="lower right"); ygrid(b)

# (c) recognizing beats producing
A = load("expa_results.json")["heldout"]
c = ax[1, 0]
Q10 = load("expa_followup_qt10.json")["heldout"]
items = [(A["A1_qt5"]["P3_gap"], "5 of its own\nanswers"), (Q10["P3_gap"], "10 of its own\nanswers")]
for i, (p, lab) in enumerate(items):
    for j, (k, col) in enumerate([("own_single_accuracy", C["light"]), ("chooser_accuracy", C["qwen_t"])]):
        m, er = err(p[k], 100)
        c.bar(i + (j - 0.5) * 0.36, m, 0.33, color=col)
        c.errorbar(i + (j - 0.5) * 0.36, m, yerr=er, color=C["ink"], lw=0.8)
c.set_xticks(range(2), [l for _, l in items], fontsize=7); c.set_xlim(-0.6, 1.6)
c.set_ylim(40, 72); c.set_ylabel("Accuracy (%)")
c.set_xlabel("Qwen3-8B (thinking on) choosing among")
c.legend([Patch(color=C["light"]), Patch(color=C["qwen_t"])], ["answering on its own", "choosing among candidates"],
         fontsize=6.8, loc="upper left")
c.set_title("(c) Recognizing beats producing", loc="left"); ygrid(c)

# (d) the probe picks better panel answers
P = V["qwen_t"]["panels"]["debate"]["accuracy"]
d_ = ax[1, 1]
bars = [("a_round0", "vote on\nfirst answers", C["light"]), ("b_finals", "vote after\ndebate", C["neutral"]),
        ("f_conf_vote", "confidence-\nweighted", C["neutral"]),
        ("c_answer_level:probe_correctness", "probe picks\nanswer", C["qwen_t"])]
for i, (k, lab, col) in enumerate(bars):
    m, er = err(P[k], 100)
    d_.bar(i, m, 0.6, color=col)
    d_.errorbar(i, m, yerr=er, color=C["ink"], lw=0.8)
    d_.text(i, P[k]["hi"] * 100 + 0.8, f"{m:.0f}%", ha="center", fontsize=7.2,
            color=C["qwen_t"] if col == C["qwen_t"] else C["ink2"], weight="bold" if col == C["qwen_t"] else None)
d_.set_xticks(range(4), [b[1] for b in bars], fontsize=6.8)
d_.set_ylim(20, 60); d_.set_ylabel("Panel accuracy (%)")
d_.set_title("(d) Activations pick better answers", loc="left"); ygrid(d_)

fig.tight_layout(h_pad=1.6)
save(fig, "fig01_glance")
