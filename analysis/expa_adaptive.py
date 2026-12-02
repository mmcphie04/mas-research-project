"""Experiment A adaptive choosing -- EXPLORATORY (requested 2026-12-02; not pre-registered). CPU only.

    python analysis/expa_adaptive.py --root runs/expab --job expab --out outputs

Specification: outputs/probe_v2_adaptive_report.md section 1.6 (committed before any result). For
A2_10 (the development-chosen headline arm), A1_qt5 and A3 on the 2,900 held-out questions: call the
chooser only if the pool disagrees AND the pool-vote margin (top-1 minus top-2 count among parsed
answers) is below a threshold t; otherwise the pool vote. Cost = the pool's samples at their measured
bank cost + the chooser's measured calls only when called. Per question everything comes from the
committed analysis code (expa_analysis.analyze: the arm's decision, pool vote, costs) and the chooser
model's exact self-voting curve (expa_analysis.sc_curve / interp). Writes outputs/expa_adaptive.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import expa_analysis as X  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mad.gen import tasks as T  # noqa: E402

ARMS = ("A2_10", "A1_qt5", "A3")


def margin(answers) -> int:
    c = sorted(Counter(a for a in answers if a >= 0).values(), reverse=True)
    return (c[0] - (c[1] if len(c) > 1 else 0)) if c else 0


def per_question(bank, choose, cost, assign, arm) -> pd.DataFrame:
    pq: dict = {}
    X.analyze(bank, choose, cost, assign, "heldout", arms={arm: T.ARMS[arm]}, per_question=pq)
    d = pq[arm].set_index("question_id")
    chooser, spec = T.ARMS[arm]
    hb = bank[bank.question_id.map(assign) == "heldout"]
    bidx = T.bank_index(hb)
    gold = hb.groupby("question_id").meta_gold.first()
    pool_s = sum(k * cost[f"bank_{m}"]["seconds"] for m, k in spec)
    rows = []
    for q in d.index:
        pool = [int(r["answer"]) for r in T.pool_rows(bidx, q, spec)]
        own = [int(r["answer"]) for r in bidx.get((chooser, q), [])]
        rows.append({"question_id": q, "margin": margin(pool), "sc": X.sc_curve(own, int(gold[q]), len(own))})
    e = pd.DataFrame(rows).set_index("question_id")
    d = d.join(e)
    d["pool_seconds"] = pool_s
    d["chooser_seconds"] = (d.cost_seconds - pool_s).clip(lower=0)
    d["unit"] = cost[f"bank_{chooser}"]["seconds"]
    return d.reset_index()


def policy(d: pd.DataFrame, t: float) -> pd.DataFrame:
    called = d.called.to_numpy() & (d.margin.to_numpy() < t)
    score = np.where(called, d.score, d.base)
    secs = d.pool_seconds.to_numpy() + np.where(called, d.chooser_seconds, 0.0)
    sc = [X.interp(c, u, s) for c, u, s in zip(d.sc, d.unit, secs, strict=True)]
    return pd.DataFrame({"question_id": d.question_id, "called": called, "score": score, "seconds": secs,
                         "sc": [v for v, _ in sc], "flag": [f for _, f in sc], "base": d.base.to_numpy()})


def measures(p: pd.DataFrame) -> dict:
    return {"accuracy": X.boot(p.score), "mean_gpu_seconds": float(p.seconds.mean()), "share_called": float(p.called.mean()),
            "minus_pool_vote": X.boot(p.score - p.base), "minus_selfvote_matched_seconds": X.boot(p.score - p.sc),
            "selfvote_flags": {k: int(v) for k, v in p.flag.value_counts().items()}}


def main(argv=None) -> int:
    from sklearn.model_selection import KFold

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "runs/expab"))
    ap.add_argument("--job", default="expab")
    ap.add_argument("--plan", default=str(ROOT / "artifacts/expab/plan"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    a = ap.parse_args(argv)
    _, assign, _ = T.load_questions(Path(a.plan))
    bank, choose, cost = X.load(Path(a.root), a.job)
    out = {"label": "EXPLORATORY (requested 2026-12-02; not pre-registered)", "split": "heldout",
           "note": "A2_10 is the development-chosen headline arm; this analysis is not part of its committed evaluation", "arms": {}}
    for arm in a.arms:
        d = per_question(bank, choose, cost, assign, arm)
        k = sum(n for _, n in T.ARMS[arm][1])
        ts = list(range(0, k + 2))  # t = 0: never call; t = k + 1: the arm as run
        pols = {t: policy(d, t) for t in ts}
        sweep = {str(t): measures(p) for t, p in pols.items()}
        oof = pd.DataFrame()
        chosen = []
        for f, (tr, te) in enumerate(KFold(n_splits=5, shuffle=True, random_state=0).split(d)):
            gain = {t: float((pols[t].score.to_numpy()[tr] - pols[t].sc.to_numpy()[tr]).mean()) for t in ts}
            best = max(ts, key=lambda t, gain=gain: (gain[t], -t))
            chosen.append({"fold": f, "t": best, "train_gain_over_selfvote": gain[best]})
            oof = pd.concat([oof, pols[best].iloc[te]])
        full = pols[k + 1]
        ref = ROOT / "artifacts/expab/analysis/expa_results.json"
        check = None
        if ref.exists() and a.root == str(ROOT / "runs/expab"):  # t = k + 1 is the arm as run: must reproduce
            c = json.loads(ref.read_text())["heldout"][arm]
            check = {"accuracy_equal": bool(np.isclose(full.score.mean(), c["accuracy"]["mean"])),
                     "P2_equal": bool(np.isclose((full.score - full.sc).mean(), c["P2_minus_sc_matched_seconds"]["mean"]))}
        out["arms"][arm] = {"pool_size": k, "chooser": T.ARMS[arm][0], "questions": len(d),
                            "reproduces_committed_arm": check,
                            "margin_counts": {int(m): int(n) for m, n in d.margin.value_counts().sort_index().items()},
                            "sweep": sweep, "cross_fitted": {**measures(oof.sort_index()), "chosen_t_per_fold": chosen}}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "expa_adaptive.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({arm: {"cross_fitted_P2": v["cross_fitted"]["minus_selfvote_matched_seconds"]} for arm, v in out["arms"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
