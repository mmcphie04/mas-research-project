"""Experiment B probe v2 -- EXPLORATORY (requested 2026-12-02; not pre-registered). CPU only.

    python analysis/expb_probe_v2.py --mode qwen_t --root runs/expab --job expab --out outputs [--threads 5] [--fast]

The specification is fixed in outputs/probe_v2_adaptive_report.md section 1 (committed before any
result): nested question-grouped CV in which the probe METHOD, FEATURE SET and hyperparameter are all
chosen in the inner loop; the output and output+peer baselines; out-of-fold stacking for the combined
model; the layer profile; panel-level rules on out-of-fold scores. Writes outputs/expb_probe_v2_<mode>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _threads(n: int):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(n)


if __name__ == "__main__":  # BLAS threads must be set before numpy loads
    _threads(int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 5)

import expb_probe_suite as S  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from expa_analysis import vote_score  # noqa: E402
from expb_analysis import boot_groups  # noqa: E402
from expb_probe import Acts  # noqa: E402

from mad.gen import archive as A  # noqa: E402
from mad.gen import tasks as T  # noqa: E402
from mad.provenance import is_complete  # noqa: E402

LAYERS = (14, 22, 31)
FSETS = ("L14@B", "L22@B", "L31@B", "cat3@B", "catBR")
GRID = {"l2": [1e-4, 1e-3, 1e-2, 1e-1, 1.0], "l1": [0.003, 0.03, 0.3], "lda": [None], "dm": [None],
        "cp": [1e-3, 1e-2, 1e-1], "pca64": [0.01, 0.1, 1.0], "mlp": [1e-3, 1e-2]}
FAST_GRID = {"l2": [1e-2], "l1": [0.03], "lda": [None], "dm": [None], "cp": [1e-2], "pca64": [0.1], "mlp": [1e-2]}
PCA_IN = {"l1", "lda", "mlp"}  # methods on the PCA-512 representation
NPC = 512


# ----------------------------------------------------------------------------- data
def load(root: Path, job: str, mode: str, assign: dict, split: str = "heldout") -> tuple[pd.DataFrame, dict]:
    """``split``: "heldout" (the launch-5 parts; the default) or "dev" (the development pilot parts, whose
    readouts hold [A, B] only -- R reads as NaN there)."""
    calls = A.read_calls(root, job)
    parts = sorted(p for p in set(calls.part) if p.startswith(f"b_{mode}_") and p.endswith("_ro") and f"__{split}_" in p)
    cols = ["request_id", "question_id", "mode", "n_options", "answer", "parsed", "meta_arm", "meta_before", "meta_gold",
            "thinking_tokens", "answer_tokens", "confidence", "meta_triple", "agent", "meta_shown_answers"]
    rows, files = [], []
    for part in parts:
        gen = A.read_rows(root, job, part[:-3]).assign(_part=part[:-3])[[*cols, "_part"]]
        for d in sorted(root.glob(f"{job}-{part}-c*")):
            if d.is_dir() and is_complete(d) and (d / "acts.npy").exists():
                ro = pd.read_parquet(d / "rows.parquet")[["request_id", "commit_closed_logprobs"]]
                rows.append(ro.merge(gen, on="request_id", how="left"))
                files.append((d / "acts.npy", len(ro)))
    df = pd.concat(rows, ignore_index=True)
    assert (df.question_id.map(assign) == split).all() and (df["mode"] == mode).all()
    acts = Acts(files)
    blocks = {(pos, layer): acts.slice(S.POS[pos], li) for pos in ("B", "R") for li, layer in enumerate(LAYERS)}
    df["unit"] = df._part + "|" + df.question_id + "|" + df.meta_triple.astype(str)
    df["arm"] = df._part.str.split("__").str[0].str.replace(f"b_{mode}_", "", regex=False)
    df["is_debate"] = df._part.str.startswith(f"b_{mode}_debate__heldout_full")
    df["ok"] = df.parsed.astype(bool) & (df.answer >= 0)
    df["hasB"] = ~np.isnan(blocks[("B", 14)]).any(1)
    df["changed"] = (df.ok & (df.answer != df.meta_before)).astype(int)
    df["correct"] = (df.ok & (df.answer == df.meta_gold)).astype(int)
    # peer features: the other two panel members' ROUND-0 answers (their meta_before)
    n_peer, last = np.zeros(len(df)), np.zeros(len(df))
    for _, g in df.groupby("unit"):
        before = g.meta_before.astype(int).to_numpy()
        for j, (i, r) in enumerate(g.iterrows()):
            peers = np.delete(before, j)
            n_peer[i] = float((peers == int(r.answer)).sum()) if r.ok else 0.0
            shown = json.loads(r.meta_shown_answers or "[]")
            last[i] = float(bool(shown) and r.ok and int(r.answer) == int(shown[-1]))
    df["peer_n_with_final"], df["peer_final_is_last_shown"] = n_peer, last
    return df, blocks


def output_features(d: pd.DataFrame) -> np.ndarray:
    conf = d.confidence.astype(float).to_numpy()
    miss = np.isnan(conf)
    return np.c_[np.where(miss, 0.0, conf), miss.astype(float), np.log1p(d.thinking_tokens.astype(float)),
                 np.log1p(d.answer_tokens.astype(float)), S.readout_features(d, True)]


def peer_features(d: pd.DataFrame) -> np.ndarray:
    return np.c_[output_features(d), d.peer_n_with_final, d.peer_final_is_last_shown, d.changed]


# ----------------------------------------------------------------------------- features (fit on the fit rows only)
def _std_fit(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-6] = 1.0
    return mu, sd


class Feats:
    """Feature sets for one fit split: standardized raw blocks, per-block PCA-512 (both fit on ``fit``)."""

    def __init__(self, blocks, fit_idx, seed=0):
        self.blocks, self.fit, self.seed, self._std, self._pca = blocks, fit_idx, seed, {}, {}

    def std(self, key):
        if key not in self._std:
            self._std[key] = _std_fit(self.blocks[key][self.fit])
        return self._std[key]

    def pca(self, key):
        if key not in self._pca:
            from sklearn.decomposition import PCA

            mu, sd = self.std(key)
            Z = (self.blocks[key][self.fit] - mu) / sd
            self._pca[key] = PCA(n_components=min(NPC, Z.shape[0] - 1, Z.shape[1]), svd_solver="randomized",
                                 random_state=self.seed).fit(Z)
        return self._pca[key]

    def get(self, fset, idx, rep):
        """rep: 'std' (standardized features) or 'pca' (PCA-512 representation)."""
        keys = {"L14@B": [("B", 14)], "L22@B": [("B", 22)], "L31@B": [("B", 31)],
                "cat3@B": [("B", la) for la in LAYERS], "catBR": [(p, la) for p in ("B", "R") for la in LAYERS]}[fset]
        if len(keys) == 1 and rep == "std":
            mu, sd = self.std(keys[0])
            return (self.blocks[keys[0]][idx] - mu) / sd
        def pcs(rows):
            out = []
            for k in keys:
                mu, sd = self.std(k)
                out.append(self.pca(k).transform((self.blocks[k][rows] - mu) / sd))
            return np.concatenate(out, 1)
        ck = ("pcstd", fset)
        if ck not in self._std:  # the PC representation is standardized too (stats from the fit rows)
            self._std[ck] = _std_fit(pcs(self.fit))
        mu, sd = self._std[ck]
        return (pcs(idx) - mu) / sd


# ----------------------------------------------------------------------------- methods
def mlp_fit(X, y, g, wd, seed=0, max_epochs=60, patience=8):
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    qs = np.unique(g)
    val_q = set(rng.permutation(qs)[: max(1, len(qs) // 10)])
    va = np.array([q in val_q for q in g])
    mu, sd = _std_fit(X[~va])
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(256, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    tr_i, va_i = np.where(~va)[0], np.where(va)[0]
    best, best_state, bad = math.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr_i), max(1, len(tr_i) // 256)):
            opt.zero_grad()
            loss_fn(net(Xt[b]).squeeze(1), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(loss_fn(net(Xt[va_i]).squeeze(1), yt[va_i])) if len(va_i) else 0.0
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        net.load_state_dict(best_state)
    net.eval()

    def score(Xn):
        with torch.no_grad():
            return net(torch.tensor((Xn - mu) / sd, dtype=torch.float32)).squeeze(1).numpy()
    return score


def fit_method(method, X, y, g, hp, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression

    if method == "l2":
        m = LogisticRegression(C=hp, max_iter=1000).fit(X, y)
        return m.decision_function
    if method == "l1":
        mu, sd = _std_fit(X)
        m = LogisticRegression(C=hp, penalty="l1", solver="liblinear", max_iter=2000).fit((X - mu) / sd, y)
        return lambda Xn: m.decision_function((Xn - mu) / sd)
    if method == "lda":
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X, y)
        return m.decision_function
    if method == "dm":
        w = X[y == 1].mean(0) - X[y == 0].mean(0)
        return lambda Xn: Xn @ w
    if method == "cp":
        rng = np.random.default_rng(seed)
        D = []
        for q in np.unique(g):
            ii = np.where(g == q)[0]
            p, n = ii[y[ii] == 1], ii[y[ii] == 0]
            if len(p) and len(n):
                pairs = [(a, b) for a in p for b in n]
                D += [X[pairs[k][0]] - X[pairs[k][1]] for k in rng.permutation(len(pairs))[:10]]
        D = np.asarray(D)
        m = LogisticRegression(C=hp, max_iter=1000, fit_intercept=False).fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
        w = m.coef_[0]
        return lambda Xn: Xn @ w
    if method == "pca64":
        p = PCA(n_components=min(64, X.shape[0] - 1, X.shape[1]), svd_solver="randomized", random_state=seed).fit(X)
        m = LogisticRegression(C=hp, max_iter=2000).fit(p.transform(X), y)
        return lambda Xn: m.decision_function(p.transform(Xn))
    if method == "mlp":
        return mlp_fit(X, y, g, hp, seed)
    raise ValueError(method)


def fit_config(cfg, blocks, fit_idx, y_fit, g_fit, apply_idx, seed=0, F=None):
    """Fit (method, fset, hp) on fit_idx; return scores for apply_idx. ``F``: a Feats fit on fit_idx
    (shared across configurations fit on the same rows)."""
    method, fset, hp = cfg
    F = F if F is not None else Feats(blocks, fit_idx, seed)
    rep = "pca" if method in PCA_IN else "std"
    return fit_method(method, F.get(fset, fit_idx, rep), y_fit, g_fit, hp, seed)(F.get(fset, apply_idx, rep))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


# ----------------------------------------------------------------------------- one target
def run_target(name, df, blocks, mask, y_all, folds, grid, log):
    """mask: target rows; folds: list of (train_q, test_q) question sets. Returns results + OOF score arrays
    (auto probe, baselines) for ALL agents with a B activation in each test fold."""
    from sklearn.linear_model import LogisticRegression

    n = len(df)
    q = df.question_id.to_numpy()
    tgt = mask & df.hasB.to_numpy()
    configs = [(m, f, hp) for m, hps in grid.items() for f in FSETS for hp in hps]
    oof = {"auto": np.full(n, np.nan), **{f"method:{m}": np.full(n, np.nan) for m in grid}, **{f"fset:{f}": np.full(n, np.nan) for f in FSETS}}
    base = {"output": np.full(n, np.nan), "output+peer": np.full(n, np.nan)}
    comb = {"output": np.full(n, np.nan), "output+peer": np.full(n, np.nan)}
    chosen = []
    for k, (trq, teq) in enumerate(folds):
        t0 = time.time()
        tr = np.where(tgt & np.isin(q, trq))[0]
        te_all = np.where(df.hasB.to_numpy() & np.isin(q, teq))[0]
        itr_l, iva_l = S._inner_split(q[tr], k)
        itr, iva = tr[itr_l], tr[iva_l]
        inner = {}
        Fi = Feats(blocks, itr, k)
        for cfg in configs:
            m, f, hp = cfg
            if len(set(y_all[itr])) < 2:
                continue
            rep = "pca" if m in PCA_IN else "std"
            try:
                s = fit_method(m, Fi.get(f, itr, rep), y_all[itr], q[itr], hp, k)(Fi.get(f, iva, rep))
                inner[cfg] = S.wq(s, y_all[iva], q[iva])
            except Exception as exc:  # noqa: BLE001 -- a config that cannot be fit is skipped, recorded
                inner[cfg] = None
                log(f"{name} fold {k} {cfg} failed: {str(exc)[:120]}")
        ok = {c: v for c, v in inner.items() if v is not None}

        def best(pred, ok=ok):
            c = [x for x in ok if pred(x)]
            return max(c, key=lambda x: (ok[x], -configs.index(x))) if c else None
        sel = {"auto": best(lambda c: True), **{f"method:{m}": best(lambda c, m=m: c[0] == m) for m in grid},
               **{f"fset:{f}": best(lambda c, f=f: c[1] == f) for f in FSETS}}
        fitted, Ft = {}, Feats(blocks, tr, k)
        for key, cfg in sel.items():
            if cfg is None:
                continue
            if cfg not in fitted:
                fitted[cfg] = fit_config(cfg, blocks, tr, y_all[tr], q[tr], te_all, k, F=Ft)
            oof[key][te_all] = fitted[cfg]
        # baselines (fit on the target rows of the training fold), applied to every test-fold agent
        for bname, fn in (("output", output_features), ("output+peer", peer_features)):
            Btr, Bte = fn(df.iloc[tr]), fn(df.iloc[te_all])
            mu, sd = _std_fit(Btr)
            bm = LogisticRegression(C=1.0, max_iter=2000).fit((Btr - mu) / sd, y_all[tr])
            base[bname][te_all] = bm.decision_function((Bte - mu) / sd)
        # out-of-fold stacking: inner 5-fold OOF probe scores on the training rows
        from sklearn.model_selection import GroupKFold

        cfg = sel["auto"]
        if cfg is None:  # no configuration could be scored on the inner hold-out: no probe in this fold
            chosen.append({"fold": k, "auto": None, "note": "no inner-scorable configuration"})
            log(f"{name} fold {k}: no inner-scorable configuration")
            continue
        s_tr = np.full(len(tr), np.nan)
        for a, b in GroupKFold(n_splits=5).split(np.zeros(len(tr)), y_all[tr], q[tr]):
            s_tr[b] = fit_config(cfg, blocks, tr[a], y_all[tr[a]], q[tr[a]], tr[b], k)
        for bname, fn in (("output", output_features), ("output+peer", peer_features)):
            Ztr = np.c_[fn(df.iloc[tr]), s_tr]
            mu, sd = _std_fit(Ztr)
            sm = LogisticRegression(C=1.0, max_iter=2000).fit((Ztr - mu) / sd, y_all[tr])
            comb[bname][te_all] = sm.decision_function((np.c_[fn(df.iloc[te_all]), oof["auto"][te_all]] - mu) / sd)
        chosen.append({"fold": k, **{key: (list(c) if c else None) for key, c in sel.items()},
                       "inner_auto_wq": ok.get(sel["auto"]), "seconds": round(time.time() - t0, 1)})
        log(f"{name} fold {k}: auto {sel['auto']} inner {ok.get(sel['auto'])} ({time.time() - t0:.0f} s)")
    ev = np.where(tgt & ~np.isnan(oof["auto"]))[0]  # rows of folds where a probe was fit
    y, g = y_all[ev], q[ev]

    def m_(s):
        return {"within_question_auroc": S.wq_boot(s[ev], y, g), "ordinary_auroc": S.auroc(s[ev], y)}
    res = {"rows": int(len(ev)), "target_rows": int(tgt.sum()), "positives": int(y.sum()), "questions": int(len(np.unique(g))),
           "auto": m_(oof["auto"]), "fixed_method": {k[7:]: m_(v) for k, v in oof.items() if k.startswith("method:")},
           "layer_profile": {k[5:]: m_(v) for k, v in oof.items() if k.startswith("fset:")},
           "baselines": {b: m_(v) for b, v in base.items()},
           "auto_minus_baseline": {b: S.wq_boot(oof["auto"][ev], y, g, base=v[ev]) for b, v in base.items()},
           "combined": {b: {**m_(v), "minus_baseline": S.wq_boot(v[ev], y, g, base=base[b][ev]),
                            "minus_probe": S.wq_boot(v[ev], y, g, base=oof["auto"][ev])} for b, v in comb.items()},
           "chosen_per_fold": chosen}
    return res, {"probe": sigmoid(oof["auto"]), "baseline": sigmoid(base["output+peer"])}


# ----------------------------------------------------------------------------- panel rules
def pick(scores: dict, gold: int) -> float:
    if not scores:
        return 0.0
    top = max(scores.values())
    lead = [a for a, v in scores.items() if np.isclose(v, top)]
    return (1.0 / len(lead)) if gold in lead else 0.0


def panel_rules(df: pd.DataFrame, sc: dict) -> pd.DataFrame:
    """sc: {name: score array aligned to df} -- probe/baseline probabilities for the two targets."""
    out = []
    conf = df.confidence.astype(float).fillna(50.0).to_numpy()
    for u, g in df.groupby("unit"):
        idx = g.index.to_numpy()
        gold = int(g.meta_gold.iloc[0])
        before = g.meta_before.astype(int).to_numpy()
        ok = g.ok.to_numpy()
        final = np.where(ok, g.answer.astype(int).to_numpy(), -1)
        r = {"unit": u, "question_id": g.question_id.iloc[0], "arm": g.arm.iloc[0], "debate": bool(g.is_debate.iloc[0]),
             "a_round0": vote_score(before.tolist(), gold), "b_finals": vote_score(final.tolist(), gold),
             "g_oracle": float(gold in set(before.tolist()) | set(final[final >= 0].tolist()))}
        w = {}
        for a, c in zip(final, conf[idx], strict=True):
            if a >= 0:
                w[a] = w.get(a, 0.0) + c / 100
        r["f_conf_vote"] = pick(w, gold)
        for name, s in sc.items():
            sv = s[idx]
            cand, wts = {}, {}
            for a, v in zip(final, sv, strict=True):
                if a >= 0 and not np.isnan(v):
                    cand.setdefault(a, []).append(v)
                    wts[a] = wts.get(a, 0.0) + v
            r[f"c_answer_level:{name}"] = pick({a: float(np.mean(v)) for a, v in cand.items()}, gold) if cand else r["b_finals"]
            r[f"d_weighted:{name}"] = pick(wts, gold) if wts else r["b_finals"]
            med = np.nanmedian(sv) if np.isfinite(sv).any() else np.nan
            gated = [int(fa) if (fa == b or (fa >= 0 and not np.isnan(v) and v > med)) else int(b)
                     for fa, b, v in zip(final, before, sv, strict=True)]
            r[f"e_gate:{name}"] = vote_score(gated, gold)
        out.append(r)
    return pd.DataFrame(out)


def summarize_panels(p: pd.DataFrame, names: list[str]) -> dict:
    res = {}
    for label, sub in (("debate", p[p.debate]), ("all_arms", p)):
        g = sub.question_id.to_numpy()
        acc = {c: boot_groups(sub[c], g) for c in sub.columns if c not in ("unit", "question_id", "arm", "debate")}
        vs_b = {c: boot_groups(sub[c] - sub.b_finals, g) for c in acc if c != "b_finals"}
        vs_base = {}
        for rule in ("c_answer_level", "d_weighted", "e_gate"):
            for tgt in ("correctness", "helpful_harmful"):
                pc, bc = f"{rule}:probe_{tgt}", f"{rule}:baseline_{tgt}"
                if pc in sub and bc in sub:
                    vs_base[f"{rule} {tgt}"] = boot_groups(sub[pc] - sub[bc], g)
        res[label] = {"units": len(sub), "questions": int(len(np.unique(g))), "accuracy": acc, "minus_b_finals": vs_b,
                      "probe_minus_matching_baseline": vs_base}
    return res


# ----------------------------------------------------------------------------- driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["qwen_nt", "qwen_t"])
    ap.add_argument("--root", default=str(ROOT / "runs/expab"))
    ap.add_argument("--job", default="expab")
    ap.add_argument("--plan", default=str(ROOT / "artifacts/expab/plan"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--fast", action="store_true", help="tests only: a one-value grid")
    a = ap.parse_args(argv)
    try:
        import torch

        torch.set_num_threads(a.threads)
    except ImportError:
        pass
    from sklearn.model_selection import GroupKFold

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
    t0 = time.time()
    _, assign, _ = T.load_questions(Path(a.plan))
    df, blocks = load(Path(a.root), a.job, a.mode, assign)
    qs = np.unique(df.question_id.to_numpy())
    folds = [(qs[tr], qs[te]) for tr, te in GroupKFold(n_splits=5).split(qs, groups=qs)]
    grid = FAST_GRID if a.fast else GRID
    ok = df.ok.to_numpy()
    targets = {"correctness": ok, "helpful_harmful": (df.changed.astype(bool) & ((df.answer == df.meta_gold) | (df.meta_before == df.meta_gold))).to_numpy()}
    res, scores = {}, {}
    for tname, mask in targets.items():
        r, s = run_target(f"{a.mode} {tname}", df, blocks, mask, df.correct.to_numpy(), folds, grid, log)
        res[tname] = r
        scores[f"probe_{tname}"], scores[f"baseline_{tname}"] = s["probe"], s["baseline"]
    panels = panel_rules(df, scores)
    out = {"label": "EXPLORATORY (requested 2026-12-02; not pre-registered)", "mode": a.mode, "split": "heldout",
           "grid": {k: [str(x) for x in v] for k, v in grid.items()}, "feature_sets": list(FSETS), "fast": a.fast,
           "targets": res, "panels": summarize_panels(panels, list(scores)), "seconds": round(time.time() - t0, 1)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"expb_probe_v2_{a.mode}.json").write_text(json.dumps(out, indent=1, default=str))
    log(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
