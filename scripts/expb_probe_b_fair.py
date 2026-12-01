"""Experiment B, EXPLORATORY (requested 2026-12-01; not pre-registered): a FAIR baseline for the
probes at B. CPU only; held-out rows.

    python scripts/expb_probe_b_fair.py --root runs/expab --job expab --out artifacts/expab/analysis [--workers 4]

The probe suite (expb_probe_suite.py) compared B-probes with the commitment readout, which is taken
BEFORE the agent writes anything (a pre-reasoning signal), while B sits at the end of the written
revision. Here targets (i) final-answer correctness and (ii) helpful vs harmful are rerun at B
against an OUTPUT baseline of signals available from the revision itself:

* the stated confidence of the revision ("Confidence: NN"; missing -> an indicator, value 0). Note:
  the confidence line is written right after the answer letter, i.e. just after B;
* log(1 + thinking tokens) and log(1 + answer tokens);
* the primary commitment-readout features (as in the suite, with the final-answer log-prob).

Everything else is the suite's: the same targets, rows, methods (L2 logistic, difference-of-means,
PCA-64 + logistic, within-question contrast pairs), 5-fold CV grouped by question with layer / C
chosen inside the training folds, combined model fit on the inner hold-out, within-question AUROC
with a question bootstrap. Reported per method: alone, minus the output baseline (paired), and
combined with it (and that minus the baseline).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import expb_probe_suite as S  # noqa: E402
import numpy as np  # noqa: E402

from mad.gen import readouts as RO  # noqa: E402
from mad.gen import tasks as T  # noqa: E402


def output_features(d) -> np.ndarray:
    conf = d.confidence.astype(float).to_numpy()
    miss = np.isnan(conf)
    return np.c_[np.where(miss, 0.0, conf), miss.astype(float), np.log1p(d.thinking_tokens.astype(float)),
                 np.log1p(d.answer_tokens.astype(float)), S.readout_features(d, True)]


def specs(df):
    return [s for s in S.targets(df) if s["pos"] == "B" and ("(i)" in s["name"] or "(ii)" in s["name"])]


def job(root: str, jobname: str, plan: str, name: str):
    t0 = time.time()
    _, assign, _ = T.load_questions(Path(plan))
    df, acts = S.load(Path(root), jobname, assign)
    spec = next(s for s in specs(df) if s["name"] == name)
    X0 = {layer: acts.slice(S.POS["B"], li) for li, layer in enumerate(RO.LAYERS)}
    mask = spec["mask"].to_numpy() & ~np.isnan(X0[RO.LAYERS[0]]).any(1)
    idx = np.where(mask)[0]
    X = {layer: Xl[idx] for layer, Xl in X0.items()}
    del X0
    d = df.iloc[idx]
    y, g = spec["label"].to_numpy()[idx].astype(int), d.question_id.to_numpy()
    if len(y) < 50 or len(np.unique(g)) < 10 or min(y.sum(), len(y) - y.sum()) < 5:
        return name, {"note": "too few rows, questions or one class", "rows": len(y), "seconds": round(time.time() - t0, 1)}
    r = S.run_target(spec, X, d, y, g, base_features=output_features(d), base_name="output")
    r["stated_confidence_missing"] = int(d.confidence.isna().sum())
    r["seconds"] = round(time.time() - t0, 1)
    return name, r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--plan", default=str(ROOT / "artifacts/expab/plan"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    _, assign, _ = T.load_questions(Path(a.plan))
    df, _ = S.load(Path(a.root), a.job, assign)
    names = [s["name"] for s in specs(df)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"label": "EXPLORATORY (requested 2026-12-01; not pre-registered)", "split": "heldout",
           "baseline": "output signals: stated confidence (+ missing indicator), log(1+thinking tokens), log(1+answer tokens), "
                       "primary commitment-readout features; the suite's earlier baseline was the readout alone (pre-reasoning)",
           "results": {}}

    def record(name, r):
        res["results"][name] = r
        (out / "expb_probe_b_fair.json").write_text(json.dumps(res, indent=1, default=str))
        print(f"[{time.strftime('%H:%M:%S')}] done {name} ({r['seconds']} s)", flush=True)

    if a.workers <= 1:
        for n in names:
            record(*job(a.root, a.job, a.plan, n))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for f in as_completed([ex.submit(job, a.root, a.job, a.plan, n) for n in names]):
                record(*f.result())
    res["results"] = {n: res["results"][n] for n in names}
    (out / "expb_probe_b_fair.json").write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
