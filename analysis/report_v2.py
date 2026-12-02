"""Builds section 2 (Results) of outputs/probe_v2_adaptive_report.md from outputs/expb_probe_v2_<mode>.json
and outputs/expa_adaptive.json. Section 1 (the specification, committed before any result) is kept
verbatim. EXPLORATORY.

    python analysis/report_v2.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
REPORT = OUT / "probe_v2_adaptive_report.md"
MODES = {"qwen_nt": "non-thinking", "qwen_t": "thinking"}
TARGETS = {"correctness": "(i) correctness", "helpful_harmful": "(ii) helpful vs harmful"}
METHODS = {"l2": "logistic L2", "l1": "logistic L1 (PCA-512)", "lda": "shrinkage LDA (PCA-512)", "dm": "difference of means",
           "cp": "contrast pairs", "pca64": "PCA-64 + logistic", "mlp": "MLP (PCA-512)"}
RULES = {"a_round0": "a. round-0 plurality", "b_finals": "b. finals plurality", "f_conf_vote": "f. stated-confidence-weighted vote",
         "g_oracle": "g. oracle ceiling"}


def ci(b, k=3):
    return f"{b['mean']:.{k}f} [{b['lo']:.{k}f}, {b['hi']:.{k}f}]" if b and "mean" in b else "–"


def dci(b, pts=False):
    if not b or "mean" not in b:
        return "–"
    f = 100 if pts else 1
    return f"{f * b['mean']:+.{1 if pts else 3}f} [{f * b['lo']:+.{1 if pts else 3}f}, {f * b['hi']:+.{1 if pts else 3}f}]"


def wq(x):
    return ci(x["within_question_auroc"])


def rule_name(c):
    if c in RULES:
        return RULES[c]
    rule, src = c.split(":")
    who, tgt = src.split("_", 1)
    r = {"c_answer_level": "c. answer-level", "d_weighted": "d. weighted vote", "e_gate": "e. relative gate"}[rule]
    return f"{r} — {'probe' if who == 'probe' else 'output+peer baseline'} ({tgt.replace('_', '/')})"


def main() -> int:
    spec = REPORT.read_text().split("## 2. Results")[0].rstrip() + "\n\n"
    P = {m: json.loads((OUT / f"expb_probe_v2_{m}.json").read_text()) for m in MODES}
    Ad = json.loads((OUT / "expa_adaptive.json").read_text())
    md = ["## 2. Results", "",
          "Everything below is out-of-fold, on Experiment B's held-out rows (probes) or Experiment A's 2,900 held-out questions "
          "(adaptive choosing). Within-question AUROC with 95% question-bootstrap intervals; differences are paired.", ""]

    # 2.1 probe targets
    md += ["### 2.1 Probes at B: auto (inner-selected method × features × hyperparameter) and baselines", "",
           "| mode | target | rows | auto probe | output baseline | output+peer baseline | auto − output+peer | combined (output+peer + probe) | combined − output+peer | combined − probe |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for m, ml in MODES.items():
        for t, tl in TARGETS.items():
            r = P[m]["targets"][t]
            c = r["combined"]["output+peer"]
            md.append(f"| {ml} | {tl} | {r['rows']} | {wq(r['auto'])} | {wq(r['baselines']['output'])} | {wq(r['baselines']['output+peer'])} | "
                      f"{dci(r['auto_minus_baseline']['output+peer'])} | {wq(c)} | {dci(c['minus_baseline'])} | {dci(c['minus_probe'])} |")
    md += ["", "Combined with the output-only baseline (for comparison with `expb_probe_b_fair`, whose combined model was fit on the "
           "inner hold-out only):", "", "| mode | target | output baseline | combined (output + probe) | combined − output baseline |", "|---|---|---|---|---|"]
    for m, ml in MODES.items():
        for t, tl in TARGETS.items():
            r = P[m]["targets"][t]
            c = r["combined"]["output"]
            md.append(f"| {ml} | {tl} | {wq(r['baselines']['output'])} | {wq(c)} | {dci(c['minus_baseline'])} |")

    # 2.2 fixed methods
    md += ["", "### 2.2 Each fixed method (feature set and hyperparameter chosen inside)", "",
           "| method | " + " | ".join(f"{MODES[m]} {TARGETS[t]}" for m in MODES for t in TARGETS) + " |",
           "|---|" + "---|" * 4]
    for k, name in METHODS.items():
        md.append(f"| {name} | " + " | ".join(wq(P[m]["targets"][t]["fixed_method"][k]) for m in MODES for t in TARGETS) + " |")

    # 2.3 layer profile
    md += ["", "### 2.3 Layer profile (feature set fixed; method and hyperparameter chosen inside)", "",
           "| feature set | " + " | ".join(f"{MODES[m]} {TARGETS[t]}" for m in MODES for t in TARGETS) + " |", "|---|" + "---|" * 4]
    for f in P["qwen_t"]["feature_sets"]:
        md.append(f"| {f} | " + " | ".join(wq(P[m]["targets"][t]["layer_profile"][f]) for m in MODES for t in TARGETS) + " |")

    # 2.4 inner choices
    md += ["", "### 2.4 Auto configuration chosen in each outer fold", "", "| mode | target | per fold (method, feature set, hyperparameter) |", "|---|---|---|"]
    modal = {}
    for m, ml in MODES.items():
        for t, tl in TARGETS.items():
            ch = [c["auto"] for c in P[m]["targets"][t]["chosen_per_fold"] if c.get("auto")]
            modal[(m, t)] = Counter(c[1] for c in ch).most_common(1)[0][0] if ch else None
            md.append(f"| {ml} | {tl} | " + "; ".join(f"{METHODS[c[0]]}, {c[1]}, {c[2]}" for c in ch) + f" (modal feature set: {modal[(m, t)]}) |")

    # 2.5 panels
    md += ["", "### 2.5 Panel-level use", ""]
    for label, desc in (("debate", "debate arm, shared panels (primary)"), ("all_arms", "all four arms' panels")):
        md += [f"**{desc}**", ""]
        for m, ml in MODES.items():
            pn = P[m]["panels"][label]
            md += [f"*{ml}: {pn['units']} panels, {pn['questions']} questions*", "", "| rule | accuracy | minus b (finals) |", "|---|---|---|"]
            for c, v in pn["accuracy"].items():
                md.append(f"| {rule_name(c)} | {ci(v)} | {'–' if c == 'b_finals' else dci(pn['minus_b_finals'][c])} |")
            md += ["", "| probe rule minus its matching baseline rule | difference (points) |", "|---|---|"]
            for k, v in pn["probe_minus_matching_baseline"].items():
                md.append(f"| {k} | {dci(v, pts=True)} |")
            md.append("")

    # 2.6 adaptive
    md += ["### 2.6 Experiment A adaptive choosing", "",
           f"{Ad['note']}. Threshold t: call the chooser only if the pool disagrees and the vote margin < t (t = 0: never; the "
           "largest t: the arm as run). Self-voting = the chooser model voting with itself at the same per-question GPU-seconds.", ""]
    for arm, v in Ad["arms"].items():
        md += [f"**{arm}** (pool {v['pool_size']}, chooser {v['chooser']}; reproduces the committed arm at the largest t: "
               f"{v['reproduces_committed_arm']})", "", "| t | accuracy | GPU-s/question | share called | minus pool vote | minus self-voting (matched s) |",
               "|---|---|---|---|---|---|"]
        for t, s in v["sweep"].items():
            md.append(f"| {t} | {ci(s['accuracy'], 4)} | {s['mean_gpu_seconds']:.3f} | {s['share_called']:.3f} | {dci(s['minus_pool_vote'])} | "
                      f"{dci(s['minus_selfvote_matched_seconds'])} |")
        c = v["cross_fitted"]
        md += ["", f"Cross-fitted (t per fold: {[x['t'] for x in c['chosen_t_per_fold']]}): accuracy {ci(c['accuracy'], 4)}, "
               f"{c['mean_gpu_seconds']:.3f} GPU-s/question, minus pool vote {dci(c['minus_pool_vote'])}, "
               f"minus self-voting {dci(c['minus_selfvote_matched_seconds'])}.", ""]

    # 2.7 GPU decision rule
    i_hits = {f"{TARGETS[t]}": modal[("qwen_t", t)] for t in TARGETS}
    cond_i = any(v in ("L14@B", "L31@B") for v in i_hits.values())
    ii = []
    for m in MODES:
        for k, v in P[m]["panels"]["debate"]["probe_minus_matching_baseline"].items():
            if "mean" in v and v["mean"] >= 0.01 and v["lo"] > -0.005:
                ii.append(f"{MODES[m]}: {k} {dci(v, pts=True)}")
    md += ["### 2.7 GPU decision rule (section 1.7)", "",
           f"- (i) modal auto feature set, thinking targets: {i_hits} → {'MET' if cond_i else 'not met'}",
           f"- (ii) debate-panel probe rule ≥ 1 point over its matching baseline rule with lower bound > −0.5 points: "
           f"{ii if ii else 'none'} → {'MET' if ii else 'not met'}",
           f"- **Decision: {'propose the richer-activation run' if (cond_i or ii) else 'stop (no richer-activation run proposed)'}**", ""]
    REPORT.write_text(spec + "\n".join(md) + "\n")
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
