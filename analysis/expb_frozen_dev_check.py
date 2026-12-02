"""Frozen development-split check -- EXPLORATORY (requested 2026-12-02). CPU only; existing activations.

    python analysis/expb_frozen_dev_check.py

Specification: outputs/frozen_dev_check.md section 1 (committed before any result). Per mode: a
correctness probe (logistic L2, L22@B, C by 5-fold question-grouped CV) and the output+peer baseline
are fit on ALL held-out rows and frozen; the development rows are scored once. Writes
outputs/expb_frozen_dev_check.json and appends section 2 to outputs/frozen_dev_check.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "analysis"))

import expb_probe_suite as S  # noqa: E402
import expb_probe_v2 as V  # noqa: E402
import numpy as np  # noqa: E402
from expb_analysis import boot_groups  # noqa: E402

from mad.gen import tasks as T  # noqa: E402

CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
OUT = ROOT / "outputs"


def fit_frozen(X, y, g, F):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    cv = {}
    for C in CS:
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y, g):
            mu, sd = V._std_fit(X[tr])
            oof[te] = LogisticRegression(C=C, max_iter=1000).fit((X[tr] - mu) / sd, y[tr]).decision_function((X[te] - mu) / sd)
        cv[C] = S.wq(oof, y, g)
    C = max(CS, key=lambda c: (cv[c], -c))
    mu, sd = V._std_fit(X)
    probe = LogisticRegression(C=C, max_iter=1000).fit((X - mu) / sd, y)
    bmu, bsd = V._std_fit(F)
    base = LogisticRegression(C=1.0, max_iter=2000).fit((F - bmu) / bsd, y)
    return {"C": C, "cv_within_question_auroc": {str(k): v for k, v in cv.items()},
            "probe": lambda Xn: V.sigmoid(probe.decision_function((Xn - mu) / sd)),
            "base": lambda Fn: V.sigmoid(base.decision_function((Fn - bmu) / bsd))}


def main() -> int:
    _, assign, _ = T.load_questions(ROOT / "artifacts/expab/plan")
    root = ROOT / "runs/expab"
    res = {"label": "FROZEN DEVELOPMENT-SPLIT CHECK (EXPLORATORY; models fit on held-out, development scored once)", "modes": {}}
    for mode in ("qwen_nt", "qwen_t"):
        dh, bh = V.load(root, "expab", mode, assign)
        mh = (dh.ok & dh.hasB).to_numpy()
        fz = fit_frozen(bh[("B", 22)][mh], dh.correct.to_numpy()[mh], dh.question_id.to_numpy()[mh], V.peer_features(dh[mh]))
        dd, bd = V.load(root, "expab", mode, assign, split="dev")
        probe = np.full(len(dd), np.nan)
        base = np.full(len(dd), np.nan)
        hb = dd.hasB.to_numpy()
        probe[hb] = fz["probe"](bd[("B", 22)][hb])
        base[hb] = fz["base"](V.peer_features(dd[hb]))
        md = (dd.ok & dd.hasB).to_numpy()
        y, g = dd.correct.to_numpy()[md], dd.question_id.to_numpy()[md]
        auroc = {"probe": {"within_question_auroc": S.wq_boot(probe[md], y, g), "ordinary_auroc": S.auroc(probe[md], y)},
                 "output+peer baseline": {"within_question_auroc": S.wq_boot(base[md], y, g), "ordinary_auroc": S.auroc(base[md], y)},
                 "probe_minus_baseline": S.wq_boot(probe[md], y, g, base=base[md]), "rows": int(md.sum())}
        sel = dd._part.str.startswith(f"b_{mode}_debate__dev").to_numpy()
        deb = dd[sel].reset_index(drop=True)  # panel_rules indexes score arrays by row position
        p = V.panel_rules(deb, {"probe": probe[sel], "baseline": base[sel]})
        q = p.question_id.to_numpy()
        panels = {"panels": len(p), "questions": int(len(np.unique(q))),
                  "accuracy": {"b_finals": boot_groups(p.b_finals, q), "c_baseline": boot_groups(p["c_answer_level:baseline"], q),
                               "c_probe": boot_groups(p["c_answer_level:probe"], q), "g_oracle": boot_groups(p.g_oracle, q)},
                  "c_probe_minus_b_finals": boot_groups(p["c_answer_level:probe"] - p.b_finals, q),
                  "c_probe_minus_c_baseline": boot_groups(p["c_answer_level:probe"] - p["c_answer_level:baseline"], q)}
        res["modes"][mode] = {"frozen_C": fz["C"], "heldout_cv_within_question_auroc": fz["cv_within_question_auroc"],
                              "heldout_fit_rows": int(mh.sum()), "dev_rows_auroc": auroc, "dev_debate_panels": panels}
    (OUT / "expb_frozen_dev_check.json").write_text(json.dumps(res, indent=1, default=str))

    def ci(b, pts=False):
        f = 100 if pts else 1
        return f"{f * b['mean']:+.1f} [{f * b['lo']:+.1f}, {f * b['hi']:+.1f}]" if pts else f"{b['mean']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"
    md = ["", "| mode | frozen C | dev rows | probe within-q AUROC | baseline within-q AUROC | probe − baseline |", "|---|---|---|---|---|---|"]
    for m, v in res["modes"].items():
        a = v["dev_rows_auroc"]
        md.append(f"| {m} | {v['frozen_C']} | {a['rows']} | {ci(a['probe']['within_question_auroc'])} | "
                  f"{ci(a['output+peer baseline']['within_question_auroc'])} | {ci(a['probe_minus_baseline'])} |")
    md += ["", "| mode | panels | b. finals plurality | c. baseline | c. probe | g. oracle | probe c − finals (pts) | probe c − baseline c (pts) |",
           "|---|---|---|---|---|---|---|---|"]
    for m, v in res["modes"].items():
        pn = v["dev_debate_panels"]
        ac = pn["accuracy"]
        md.append(f"| {m} | {pn['panels']} | {ci(ac['b_finals'])} | {ci(ac['c_baseline'])} | {ci(ac['c_probe'])} | {ci(ac['g_oracle'])} | "
                  f"{ci(pn['c_probe_minus_b_finals'], True)} | {ci(pn['c_probe_minus_c_baseline'], True)} |")
    rp = OUT / "frozen_dev_check.md"
    spec = rp.read_text().split("## 2. Results")[0].rstrip()
    rp.write_text(spec + "\n\n## 2. Results\n" + "\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
