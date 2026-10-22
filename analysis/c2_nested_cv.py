"""Nested cross-validation of the whole protocol for the five tools (Table 5).

Every step, from the correlation ranking to the choice of k, is re-run inside each training fold
of a 10-fold x 10-repeat split (seed 42), with scaling fit on the training fold only. Reports the
mean and SD over repeats of the pooled out-of-fold R2.

    python3 c2_nested_cv.py      (about 2 minutes)
"""
import os, json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")
np.random.seed(42)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "c1_robustness_dataset.csv")
TARGET = "Writing_Quality_Sum_Score"
ENCV = dict(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], alphas=np.logspace(-3, 1, 30),
            cv=10, max_iter=5000, random_state=42)
GRID = (5, 10, 15, 20, 25)
COH = ("DES", "PCN", "PCR", "PC", "CN", "SM", "SYN", "DR", "CO", "REF", "LD")
N_SPLITS, N_REPEATS = 10, 10


def vif_max(X):
    Xs = StandardScaler().fit_transform(X)
    worst, arg = -np.inf, 0
    for i in range(Xs.shape[1]):
        try:
            v = variance_inflation_factor(Xs, i)
            v = v if np.isfinite(v) and v < 1e10 else np.inf
        except Exception:
            v = np.inf
        if v > worst:
            worst, arg = v, i
    return worst, arg


def fit_protocol(train, pool):
    """Run the full selection protocol on a training fold; return fitted pieces."""
    y = train[TARGET]
    n = len(train)
    scored = [(f, abs(train[f].corr(y))) for f in pool]
    ranked = [f for f, r in sorted([s for s in scored if pd.notna(s[1])],
                                   key=lambda s: s[1], reverse=True)]
    best = None
    for k in sorted(set(min(k, len(pool)) for k in GRID)):
        cur = list(ranked[:k])
        while len(cur) >= 2:
            mv, idx = vif_max(train[cur])
            if mv <= 10:
                break
            cur.pop(idx)
        if len(cur) < 2:
            continue
        scaler = StandardScaler().fit(train[cur])
        model = ElasticNetCV(**ENCV).fit(scaler.transform(train[cur]), y)
        r2 = r2_score(y, model.predict(scaler.transform(train[cur])))
        p = len(cur)
        adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
        mv, _ = vif_max(train[cur])
        ok = mv < 10
        cand = dict(feats=cur, scaler=scaler, model=model, adj=adj, p=p, k=k, vif_ok=ok)
        if best is None or (ok and not best["vif_ok"]) or \
           (ok == best["vif_ok"] and (adj, -p) > (best["adj"], -best["p"])):
            best = cand
    return best


def nested_cv(df, pool, label):
    d = df.dropna(subset=pool).reset_index(drop=True)
    y = d[TARGET].values
    n = len(d)
    rkf = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
    preds = np.full((N_REPEATS, n), np.nan)
    ks, ps = [], []
    for fold_i, (tr, te) in enumerate(rkf.split(d)):
        rep = fold_i // N_SPLITS
        sel = fit_protocol(d.iloc[tr], pool)
        yhat = sel["model"].predict(sel["scaler"].transform(d.iloc[te][sel["feats"]]))
        preds[rep, te] = yhat
        ks.append(sel["k"]); ps.append(sel["p"])
    rep_r2 = np.array([r2_score(y, preds[r]) for r in range(N_REPEATS)])
    out = dict(label=label, n=n,
               nested_r2_mean=float(rep_r2.mean()), nested_r2_sd=float(rep_r2.std()),
               nested_r2_min=float(rep_r2.min()), nested_r2_max=float(rep_r2.max()),
               k_selected=pd.Series(ks).value_counts().to_dict(),
               p_median=float(np.median(ps)))
    print(f"{label:<12} n={n}  nested R2 = {out['nested_r2_mean']:.3f} +/- {out['nested_r2_sd']:.3f} "
          f"(range {out['nested_r2_min']:.3f}..{out['nested_r2_max']:.3f})  "
          f"median p={out['p_median']:.0f}  k counts={out['k_selected']}")
    return out


def main():
    df = pd.read_csv(DATA)
    pools = {
        "OST": [c for c in df.columns if c.startswith("NLTK")],
        "T.E.R.A.": [c for c in df.columns if c.startswith("TERA_")],
        "Coh-Metrix": [c for c in df.columns if c.startswith(COH) and not c.endswith("_Reversed")],
        "L2SCA": [c for c in df.columns if c.startswith("SCA_")],
        "LCA": [c for c in df.columns if c.startswith("LCA_")],
    }
    print(f"Nested CV: outer {N_SPLITS}-fold x {N_REPEATS} repeats; full protocol re-run per training fold.")
    print(f"{'Tool':<12} {'apparent Adj R2 (Table 5)':<28}")
    apparent = {"OST": .421, "T.E.R.A.": .109, "Coh-Metrix": .096, "L2SCA": .022, "LCA": .039}
    results = []
    for t, pool in pools.items():
        results.append(nested_cv(df, pool, t))
        results[-1]["apparent_adj_r2"] = apparent[t]
    with open(os.path.join(HERE, "c2_nested_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print("\nSaved c2_nested_results.json")


if __name__ == "__main__":
    main()
