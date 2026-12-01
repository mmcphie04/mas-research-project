"""Experiment B, EXPLORATORY (requested 2026-12-01; not pre-registered): would gating revisions with
a B-probe help? CPU only; held-out rows; per mode.

    python scripts/expb_gate_sim.py --root runs/expab --job expab --out artifacts/expab/analysis

Simulation on the SHARED DEBATE PANELS (the debate arm's 440 non-thinking / 393 thinking held-out
panels). Every changed agent's revision (parsed, new answer != previous answer) is either accepted
(the new answer stands) or rejected (the agent keeps its previous answer); unchanged agents are
untouched; an unparsed revision does not vote, under every policy. Panel accuracy = the plurality
of the three agents' final answers, exact expected accuracy (ties 1/k), as in the B analysis.

Policies:
* accept-all (debate as run); reject-all (every changed agent keeps its previous answer);
* stated-confidence gate: accept iff the revision's stated confidence >= a threshold (a missing
  confidence accepts);
* probe gate: accept iff the B-probe's correctness score for the new answer >= a threshold (an
  agent without a B activation accepts);
* ceiling (reference only): accept iff the new answer is correct.

Probe: L2 logistic (standardized) on the residual stream at B predicting final-answer correctness,
CROSS-FITTED with 5 folds grouped by question over all held-out agents of the mode with a parsed
revision and a B activation (all four arms). Inside each training fold: layer and C chosen on a
grouped inner hold-out (within-question AUROC, as in expb_probe_suite.py); training-fold scores for
threshold choice are out-of-fold within the training fold (3 grouped inner folds); both thresholds
maximize the training fold's debate changed agents' correctness after gating (accept -> new answer
correct; reject -> previous answer correct), over every observed value plus accept-all /
reject-all. The probe refit on the whole training fold scores the test fold.

Reported per mode: panel accuracy per policy and paired differences (probe - accept-all,
probe - reject-all, probe - confidence, confidence - accept-all), question bootstrap (10,000,
seed 0); accepted share and chosen thresholds per fold.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import expb_probe_suite as S  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from expa_analysis import vote_score  # noqa: E402
from expb_analysis import boot_groups  # noqa: E402

from mad.gen import readouts as RO  # noqa: E402
from mad.gen import tasks as T  # noqa: E402


def best_threshold(score, new_ok, old_ok):
    """Threshold t (accept iff score >= t) maximizing the gated correctness; candidates: every value,
    plus -inf (accept all) and +inf (reject all). Ties: the lowest threshold (closest to accept-all)."""
    cands = np.r_[-np.inf, np.unique(score[np.isfinite(score)]), np.inf]
    vals = [np.mean(np.where(score >= t, new_ok, old_ok)) for t in cands]
    return float(cands[int(np.argmax(vals))])


def select_config(X, y, g, tr, fold):
    best = None
    itr, iva = S._inner_split(g[tr], fold)
    itr, iva = tr[itr], tr[iva]
    for layer, Xl in X.items():
        for C in S.CS:
            v = S.wq(S.fit("logistic", Xl[itr], y[itr], g[itr], C)(Xl[iva]), y[iva], g[iva])
            if v is not None and (best is None or v > best[0]):
                best = (v, layer, C)
    return best[1], best[2]


def simulate(df: pd.DataFrame, acts, mode: str, log=print) -> dict:
    from sklearn.model_selection import GroupKFold

    parsed = df.parsed.astype(bool) & (df.answer >= 0)
    X0 = {layer: acts.slice(S.POS["B"], li) for li, layer in enumerate(RO.LAYERS)}
    hasb = ~np.isnan(X0[RO.LAYERS[0]]).any(1)
    pop = np.where((df["mode"] == mode).to_numpy() & parsed.to_numpy() & hasb)[0]
    X = {layer: Xl[pop] for layer, Xl in X0.items()}
    del X0
    d = df.iloc[pop].reset_index(drop=True)
    y, g = (d.answer == d.meta_gold).astype(int).to_numpy(), d.question_id.to_numpy()
    is_deb = d._part.str.startswith(f"b_{mode}_debate__heldout_full").to_numpy()
    changed = (d.answer != d.meta_before).to_numpy()
    new_ok, old_ok = (d.answer == d.meta_gold).to_numpy(), (d.meta_before == d.meta_gold).to_numpy()
    conf = d.confidence.astype(float).fillna(np.inf).to_numpy()  # missing confidence accepts
    score = np.full(len(d), np.nan)
    acc_p, acc_c, folds = np.zeros(len(d), bool), np.zeros(len(d), bool), []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, g)):
        layer, C = select_config(X, y, g, tr, fold)
        oof = np.full(len(d), np.nan)
        for itr, ite in GroupKFold(n_splits=3).split(np.zeros(len(tr)), y[tr], g[tr]):
            oof[tr[ite]] = S.fit("logistic", X[layer][tr[itr]], y[tr[itr]], g[tr[itr]], C)(X[layer][tr[ite]])
        sel = tr[is_deb[tr] & changed[tr]]
        tp = best_threshold(oof[sel], new_ok[sel], old_ok[sel])
        tc = best_threshold(conf[sel], new_ok[sel], old_ok[sel])
        score[te] = S.fit("logistic", X[layer][tr], y[tr], g[tr], C)(X[layer][te])
        acc_p[te], acc_c[te] = score[te] >= tp, conf[te] >= tc
        folds.append({"fold": fold, "layer": layer, "C": C, "probe_threshold": tp, "confidence_threshold": tc,
                      "train_debate_changed": int(len(sel))})
        log(json.dumps({"mode": mode, **folds[-1]}))

    # every debate agent of the mode (including unparsed or B-less ones), with its gated answers
    deb = df[df._part.str.startswith(f"b_{mode}_debate__heldout_full")].copy()
    key = d.request_id.to_numpy()
    gate_p = dict(zip(key, acc_p, strict=True))
    gate_c = dict(zip(key, acc_c, strict=True))
    out_rows = []
    for _, h in deb.groupby(["question_id", "meta_triple"]):
        gold = int(h.meta_gold.iloc[0])
        fin = {p: [] for p in ("accept_all", "reject_all", "confidence_gate", "probe_gate", "ceiling")}
        for r in h.itertuples():
            ok = bool(r.parsed) and r.answer >= 0
            if not ok:
                for p in fin:
                    fin[p].append(-1)
                continue
            new, old = int(r.answer), int(r.meta_before)
            if new == old:
                for p in fin:
                    fin[p].append(new)
                continue
            fin["accept_all"].append(new)
            fin["reject_all"].append(old)
            fin["confidence_gate"].append(new if gate_c.get(r.request_id, True) else old)
            fin["probe_gate"].append(new if gate_p.get(r.request_id, True) else old)
            fin["ceiling"].append(new if new == gold else old)
        out_rows.append({"question_id": h.question_id.iloc[0], **{p: vote_score(a, gold) for p, a in fin.items()}})
    p = pd.DataFrame(out_rows)
    dch = is_deb & changed
    res = {"panels": len(p), "questions": int(p.question_id.nunique()), "debate_changed_agents": int(dch.sum()),
           "debate_changed_without_B": int(((deb.parsed.astype(bool)) & (deb.answer >= 0) & (deb.answer != deb.meta_before)).sum() - dch.sum()),
           "accepted_share": {"probe_gate": float(acc_p[dch].mean()), "confidence_gate": float(acc_c[dch].mean())},
           "accepted_new_correct_rate": {"probe_gate": float(new_ok[dch & acc_p].mean()) if (dch & acc_p).any() else None,
                                         "confidence_gate": float(new_ok[dch & acc_c].mean()) if (dch & acc_c).any() else None,
                                         "accept_all": float(new_ok[dch].mean())},
           "panel_accuracy": {k: boot_groups(p[k], p.question_id) for k in ("accept_all", "reject_all", "confidence_gate", "probe_gate", "ceiling")},
           "paired": {f"{a} - {b}": boot_groups(p[a] - p[b], p.question_id) for a, b in
                      (("probe_gate", "accept_all"), ("probe_gate", "reject_all"), ("probe_gate", "confidence_gate"),
                       ("confidence_gate", "accept_all"), ("reject_all", "accept_all"))},
           "folds": folds}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--plan", default=str(ROOT / "artifacts/expab/plan"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", nargs="+", default=["qwen_nt", "qwen_t"])
    a = ap.parse_args(argv)
    _, assign, _ = T.load_questions(Path(a.plan))
    df, acts = S.load(Path(a.root), a.job, assign)
    res = {"label": "EXPLORATORY (requested 2026-12-01; not pre-registered)", "split": "heldout", "probe": "L2 logistic @B, correctness",
           "results": {}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for mode in a.modes:
        t0 = time.time()
        res["results"][mode] = simulate(df, acts, mode, log=lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True))
        res["results"][mode]["seconds"] = round(time.time() - t0, 1)
        (out / "expb_gate_sim.json").write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
