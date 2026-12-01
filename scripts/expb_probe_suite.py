"""Experiment B probe suite on HELD-OUT rows -- EXPLORATORY (requested 2026-12-01; not pre-registered).
CPU only. The committed dev -> held-out probes (scripts/expb_probe.py) trained on only 108-128
development rows and could not analyse R; this suite uses the launch-5 held-out rows, which hold
activations at A, B and R (A is not used: it failed its positive control).

    python scripts/expb_probe_suite.py --root runs/expab --job expab --out artifacts/expab/analysis [--workers 5]

Design (every number is out-of-fold):
* Outer: 5-fold cross-validation grouped by question (GroupKFold).
* Inside each training fold: a grouped inner hold-out (25% of the training questions) chooses the
  layer (14 / 22 / 31) and the regularization C (0.001 / 0.01 / 0.1; difference-of-means has no C)
  by within-question AUROC (positive controls: accuracy); the chosen configuration is refit on the
  whole training fold and scores the test fold.
* Methods: L2 logistic (standardized); difference-of-means direction (standardized; score = x . w);
  PCA-64 + L2 logistic; within-question contrast pairs (logistic without intercept on standardized
  differences x_pos - x_neg of up to 10 seeded pairs per training question; score = x . w).
* Readout baseline: L2 logistic on letter-invariant features of the PRIMARY commitment readout
  (closed-think log-probs, normalized over the question's options): the 4 largest log-probs
  (sorted), the entropy, the log-prob on the agent's previous answer, and -- for targets defined on
  the final answer, (i) and (ii) -- the log-prob on the agent's final stated answer (left out for
  will-change, where it would encode the outcome). Fit on the training fold.
* Combined: L2 logistic on [readout features, probe score], fit on the inner hold-out (probe scores
  from the inner-training model), applied to the test fold with the probe refit on the whole
  training fold.
* Measures: within-question AUROC (primary; positive-negative pairs from the same question, ties
  1/2) with a question bootstrap (10,000, seed 0); ordinary AUROC beside it; each method and each
  combined model minus the readout baseline, paired, question bootstrap.

Positive controls (multiclass, accuracy vs the majority-class rate; L2 logistic, layer and C chosen
inside the training folds; a seeded question-grouped subsample of <= 3,000 agents per mode):
* PC-B: decode the agent's final stated letter from B;
* PC-R: decode the argmax of the commitment readout taken at R (``commit_logprobs``, the readout
  of the same forward pass as R).

Targets, per mode: (i) final-answer correctness, all agents with a parsed revision, at B and at R;
(ii) helpful vs harmful among changed agents (one of before / after is correct), at B and at R;
(iii) will-change, agents with a parsed revision in the peer arms, at R.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from expb_probe import Acts, within_q_auroc  # noqa: E402

from mad.gen import archive as A  # noqa: E402
from mad.gen import readouts as RO  # noqa: E402
from mad.gen import tasks as T  # noqa: E402
from mad.provenance import is_complete  # noqa: E402

N_BOOT = 10000
POS = {"B": 1, "R": 2}
CS = (0.001, 0.01, 0.1)
METHODS = ("logistic", "diffmeans", "pca64", "contrast")
PC_MAX = 3000


# ----------------------------------------------------------------------------- data
def load(root: Path, job: str, assign: dict) -> tuple[pd.DataFrame, Acts]:
    calls = A.read_calls(root, job)
    parts = sorted(p for p in set(calls.part) if p.startswith("b_") and p.endswith("_ro") and "__heldout_" in p)
    cols = ["request_id", "question_id", "mode", "n_options", "answer", "parsed", "meta_arm", "meta_before", "meta_gold",
            "thinking_tokens", "answer_tokens", "confidence", "meta_triple", "_part"]
    rows, files = [], []
    for part in parts:
        gen = A.read_rows(root, job, part[:-3]).assign(_part=part[:-3])[cols]
        for d in sorted(root.glob(f"{job}-{part}-c*")):
            if d.is_dir() and is_complete(d) and (d / "acts.npy").exists():
                ro = pd.read_parquet(d / "rows.parquet")[["request_id", "commit_logprobs", "commit_closed_logprobs"]]
                rows.append(ro.merge(gen, on="request_id", how="left"))
                files.append((d / "acts.npy", len(ro)))
    df = pd.concat(rows, ignore_index=True)
    assert (df.question_id.map(assign) == "heldout").all()
    return df, Acts(files)


def readout_features(d: pd.DataFrame, with_final: bool) -> np.ndarray:
    out = []
    for lp, b, a in zip(d.commit_closed_logprobs, d.meta_before.astype(int), d.answer.astype(int), strict=True):
        lp = np.asarray(lp, float)
        top = np.sort(lp)[::-1][:4]
        top = np.pad(top, (0, 4 - len(top)), constant_values=-30.0)
        ent = float(-(np.exp(lp) * lp).sum())
        f = [*top, ent, lp[b]]
        if with_final:
            f.append(lp[a] if a >= 0 else -30.0)
        out.append(f)
    return np.asarray(out, float)


def targets(df: pd.DataFrame) -> list[dict]:
    parsed = df.parsed.astype(bool) & (df.answer >= 0)
    changed = parsed & (df.answer != df.meta_before)
    hh = changed & ((df.answer == df.meta_gold) | (df.meta_before == df.meta_gold))
    peer = parsed & (df.meta_arm != "alone")
    out = []
    for mode in ("qwen_nt", "qwen_t"):
        m = df["mode"] == mode
        for pos in ("B", "R"):
            out.append({"name": f"{mode} (i) correctness @{pos}", "mode": mode, "pos": pos, "mask": m & parsed,
                        "label": (df.answer == df.meta_gold).astype(int), "with_final": True})
            out.append({"name": f"{mode} (ii) helpful vs harmful @{pos}", "mode": mode, "pos": pos, "mask": m & hh,
                        "label": (df.answer == df.meta_gold).astype(int), "with_final": True})
        out.append({"name": f"{mode} (iii) will-change @R", "mode": mode, "pos": "R", "mask": m & peer,
                    "label": changed.astype(int), "with_final": False})
    return out


def controls(df: pd.DataFrame) -> list[dict]:
    parsed = df.parsed.astype(bool) & (df.answer >= 0)
    out = []
    for mode in ("qwen_nt", "qwen_t"):
        m = df["mode"] == mode
        out.append({"name": f"{mode} PC-B final letter @B", "mode": mode, "pos": "B", "mask": m & parsed,
                    "label": df.answer.astype(int), "multiclass": True})
        out.append({"name": f"{mode} PC-R readout argmax @R", "mode": mode, "pos": "R", "mask": m,
                    "label": pd.Series([int(np.argmax(x)) for x in df.commit_logprobs], index=df.index), "multiclass": True})
    return out


# ----------------------------------------------------------------------------- measures
def wq_parts(scores, y, g) -> pd.DataFrame:
    d = pd.DataFrame({"s": scores, "y": y, "g": g})
    rec = []
    for q, h in d.groupby("g"):
        n, den = within_q_auroc(h.s.to_numpy(), h.y.to_numpy(), np.zeros(len(h)))
        if den:
            rec.append((q, n, den))
    return pd.DataFrame(rec, columns=["g", "n", "d"]).set_index("g")


def wq(scores, y, g) -> float | None:
    p = wq_parts(scores, y, g)
    return float(p.n.sum() / p.d.sum()) if len(p) else None


def wq_boot(scores, y, g, base=None) -> dict:
    """Within-question AUROC (or, with ``base``, its difference from ``base``), question bootstrap."""
    p = wq_parts(scores, y, g)
    if base is not None:
        p = p.join(wq_parts(base, y, g), rsuffix="_b")
    if not len(p):
        return {"pairs": 0}
    idx = np.random.default_rng(0).integers(0, len(p), (N_BOOT, len(p)))
    n, d = p.n.to_numpy(), p.d.to_numpy()
    if base is None:
        b, mean = n[idx].sum(1) / d[idx].sum(1), n.sum() / d.sum()
    else:
        nb = p.n_b.to_numpy()
        b, mean = (n[idx].sum(1) - nb[idx].sum(1)) / d[idx].sum(1), (n.sum() - nb.sum()) / d.sum()
    return {"questions": len(p), "pairs": int(d.sum()), "mean": float(mean), "lo": float(np.quantile(b, .025)),
            "hi": float(np.quantile(b, .975))}


def acc_boot(correct, g) -> dict:
    d = pd.DataFrame({"c": np.asarray(correct, float), "g": g}).groupby("g").c.agg(["sum", "count"])
    s, c = d["sum"].to_numpy(), d["count"].to_numpy()
    idx = np.random.default_rng(0).integers(0, len(d), (N_BOOT, len(d)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return {"n": int(c.sum()), "questions": len(d), "mean": float(s.sum() / c.sum()), "lo": float(np.quantile(b, .025)),
            "hi": float(np.quantile(b, .975))}


def auroc(scores, y) -> float | None:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None


# ----------------------------------------------------------------------------- methods
def _std(Xtr):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-6] = 1.0
    return mu, sd


def fit(method, X, y, g, C, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression

    mu, sd = _std(X)
    Z = (X - mu) / sd
    if method == "logistic":
        clf = LogisticRegression(C=C, max_iter=500).fit(Z, y)
        return lambda Xt: clf.decision_function((Xt - mu) / sd)
    if method == "diffmeans":
        w = Z[y == 1].mean(0) - Z[y == 0].mean(0)
        return lambda Xt: ((Xt - mu) / sd) @ w
    if method == "pca64":
        pca = PCA(n_components=min(64, Z.shape[0] - 1, Z.shape[1]), svd_solver="randomized", random_state=seed).fit(Z)
        clf = LogisticRegression(C=C, max_iter=1000).fit(pca.transform(Z), y)
        return lambda Xt: clf.decision_function(pca.transform((Xt - mu) / sd))
    if method == "contrast":
        rng = np.random.default_rng(seed)
        D = []
        for q in np.unique(g):
            ii = np.where(g == q)[0]
            p, n = ii[y[ii] == 1], ii[y[ii] == 0]
            if len(p) and len(n):
                pairs = [(a, b) for a in p for b in n]
                for k in rng.permutation(len(pairs))[:10]:
                    D.append(Z[pairs[k][0]] - Z[pairs[k][1]])
        D = np.asarray(D)
        clf = LogisticRegression(C=C, max_iter=500, fit_intercept=False).fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
        w = clf.coef_[0]
        return lambda Xt: ((Xt - mu) / sd) @ w
    raise ValueError(method)


def fit_multiclass(X, y, C):
    from sklearn.linear_model import LogisticRegression

    mu, sd = _std(X)
    clf = LogisticRegression(C=C, max_iter=500).fit((X - mu) / sd, y)
    return lambda Xt: clf.predict((Xt - mu) / sd)


def _inner_split(g, seed):
    from sklearn.model_selection import GroupShuffleSplit

    return next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(np.zeros(len(g)), groups=g))


def run_target(spec: dict, X_by_layer: dict, d: pd.DataFrame, y: np.ndarray, g: np.ndarray,
               base_features: np.ndarray | None = None, base_name: str = "readout") -> dict:
    """``base_features`` replaces the readout baseline's features (default: readout_features);
    ``base_name`` names it in the output keys."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    R = readout_features(d, spec["with_final"]) if base_features is None else base_features
    oof = {m: np.full(len(y), np.nan) for m in METHODS}
    comb = {m: np.full(len(y), np.nan) for m in METHODS}
    base = np.full(len(y), np.nan)
    chosen = {m: [] for m in METHODS}
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, g)):
        mu, sd = _std(R[tr])
        bclf = LogisticRegression(C=1.0, max_iter=1000).fit((R[tr] - mu) / sd, y[tr])
        base[te] = bclf.decision_function((R[te] - mu) / sd)
        itr, iva = _inner_split(g[tr], fold)
        itr, iva = tr[itr], tr[iva]
        for m in METHODS:
            best = None
            for layer, Xl in X_by_layer.items():
                for C in ([None] if m == "diffmeans" else CS):
                    if len(set(y[itr])) < 2:
                        continue
                    s = fit(m, Xl[itr], y[itr], g[itr], C, seed=fold)(Xl[iva])
                    v = wq(s, y[iva], g[iva])
                    if v is not None and (best is None or v > best[0]):
                        best = (v, layer, C, s)
            if best is None:
                continue
            _, layer, C, s_va = best
            chosen[m].append({"fold": fold, "layer": layer, "C": C, "inner_wq_auroc": round(best[0], 4)})
            oof[m][te] = fit(m, X_by_layer[layer][tr], y[tr], g[tr], C, seed=fold)(X_by_layer[layer][te])
            F = np.c_[R[iva], s_va]
            fmu, fsd = _std(F)
            cclf = LogisticRegression(C=1.0, max_iter=1000).fit((F - fmu) / fsd, y[iva])
            comb[m][te] = cclf.decision_function((np.c_[R[te], oof[m][te]] - fmu) / fsd)
    res = {"rows": len(y), "positives": int(y.sum()), "questions": int(len(np.unique(g))),
           f"{base_name}_baseline": {"within_question_auroc": wq_boot(base, y, g), "ordinary_auroc": auroc(base, y)}}
    for m in METHODS:
        ok = ~np.isnan(oof[m])
        if not ok.all():
            res[m] = {"note": "not fit in every fold"}
            continue
        res[m] = {"within_question_auroc": wq_boot(oof[m], y, g), "ordinary_auroc": auroc(oof[m], y),
                  f"minus_{base_name}": wq_boot(oof[m], y, g, base=base),
                  f"combined_with_{base_name}": {"within_question_auroc": wq_boot(comb[m], y, g), "ordinary_auroc": auroc(comb[m], y),
                                                 f"minus_{base_name}": wq_boot(comb[m], y, g, base=base)},
                  "chosen_per_fold": chosen[m]}
    return res


def run_control(spec: dict, X_by_layer: dict, y: np.ndarray, g: np.ndarray) -> dict:
    from sklearn.model_selection import GroupKFold

    pred, chosen = np.full(len(y), -1), []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, g)):
        itr, iva = _inner_split(g[tr], fold)
        itr, iva = tr[itr], tr[iva]
        best = None
        if len(set(y[tr])) < 2:  # one class in the training fold: predict it
            pred[te] = y[tr][0]
            continue
        for layer, Xl in X_by_layer.items():
            for C in CS:
                if len(set(y[itr])) < 2:
                    continue
                v = float(np.mean(fit_multiclass(Xl[itr], y[itr], C)(Xl[iva]) == y[iva]))
                if best is None or v > best[0]:
                    best = (v, layer, C)
        if best is None:
            best = (float("nan"), RO.LAYERS[-1], CS[1])
        chosen.append({"fold": fold, "layer": best[1], "C": best[2], "inner_accuracy": round(best[0], 4)})
        pred[te] = fit_multiclass(X_by_layer[best[1]][tr], y[tr], best[2])(X_by_layer[best[1]][te])
    vals, counts = np.unique(y, return_counts=True)
    return {"rows": len(y), "questions": int(len(np.unique(g))), "classes": int(len(vals)),
            "accuracy": acc_boot(pred == y, g), "majority_class_rate": float(counts.max() / len(y)), "chosen_per_fold": chosen}


# ----------------------------------------------------------------------------- driver
def job(root: str, jobname: str, plan: str, spec_name: str) -> tuple[str, dict]:
    t0 = time.time()
    _, assign, _ = T.load_questions(Path(plan))
    df, acts = load(Path(root), jobname, assign)
    spec = next(s for s in targets(df) + controls(df) if s["name"] == spec_name)
    mask = spec["mask"].to_numpy() & np.ones(len(df), bool)
    pos = POS[spec["pos"]]
    X0 = {layer: acts.slice(pos, li) for li, layer in enumerate(RO.LAYERS)}
    mask &= ~np.isnan(X0[RO.LAYERS[0]]).any(1)
    idx = np.where(mask)[0]
    if spec.get("multiclass"):
        g_all = df.question_id.to_numpy()[idx]
        qs = np.random.default_rng(0).permutation(np.unique(g_all))
        keep, n = set(), 0
        for q in qs:  # question-grouped subsample of <= PC_MAX agents
            k = int((g_all == q).sum())
            if n + k > PC_MAX:
                break
            keep.add(q)
            n += k
        idx = idx[np.isin(g_all, list(keep))]
    X = {layer: Xl[idx] for layer, Xl in X0.items()}
    del X0
    d = df.iloc[idx]
    y, g = spec["label"].to_numpy()[idx].astype(int), d.question_id.to_numpy()
    if len(y) < 50 or len(np.unique(g)) < 10 or len(np.unique(y)) < 2 or (
            not spec.get("multiclass") and min(y.sum(), len(y) - y.sum()) < 5):
        return spec_name, {"note": "too few rows, questions or one class", "rows": len(y), "seconds": round(time.time() - t0, 1)}
    r = run_control(spec, X, y, g) if spec.get("multiclass") else run_target(spec, X, d, y, g)
    r["seconds"] = round(time.time() - t0, 1)
    return spec_name, r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--plan", default=str(ROOT / "artifacts/expab/plan"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--only", nargs="*", default=None, help="run only these spec names (testing)")
    a = ap.parse_args(argv)
    _, assign, _ = T.load_questions(Path(a.plan))
    df, _ = load(Path(a.root), a.job, assign)
    names = [s["name"] for s in controls(df) + targets(df)]
    names = [n for n in names if a.only is None or n in a.only]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"label": "EXPLORATORY (requested 2026-12-01; not pre-registered)", "split": "heldout",
           "design": __doc__.split("Design (every number is out-of-fold):", 1)[1].strip(), "results": {}}
    def record(name, r):
        res["results"][name] = r
        (out / "expb_probe_suite.json").write_text(json.dumps(res, indent=1, default=str))
        print(f"[{time.strftime('%H:%M:%S')}] done {name} ({r['seconds']} s)", flush=True)

    if a.workers <= 1:
        for n in names:
            record(*job(a.root, a.job, a.plan, n))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for f in as_completed([ex.submit(job, a.root, a.job, a.plan, n) for n in names]):
                record(*f.result())
    res["results"] = {n: res["results"][n] for n in names}
    (out / "expb_probe_suite.json").write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
