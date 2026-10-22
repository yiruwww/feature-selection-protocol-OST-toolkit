"""Paired bootstrap intervals for the two tool-comparison margins (Section 3.5).

Both selected models are refit on the same 1,000 resamples and the difference in adjusted R2
is taken: OST vs T.E.R.A. on the full criterion, OST vs Coh-Metrix on the mechanics-free one.
The intervals are conditional on the selected feature sets and penalties.

    python3 c1_paired_bootstrap.py
"""
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")
np.random.seed(42)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "c1_robustness_dataset.csv")
ENCV = dict(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], alphas=np.logspace(-3, 1, 30),
            cv=10, max_iter=5000, random_state=42)
GRID = (5, 10, 15, 20, 25)
COH = ("DES", "PCN", "PCR", "PC", "CN", "SM", "SYN", "DR", "CO", "REF", "LD")
N_BOOT = 1000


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


def select(d, pool, target):
    """Standard protocol; returns the selected feature set and tuned penalties."""
    dd = d.dropna(subset=pool)
    y = dd[target]
    n = len(dd)
    scored = [(f, abs(dd[f].corr(y))) for f in pool]
    ranked = [f for f, r in sorted([s for s in scored if pd.notna(s[1])],
                                   key=lambda s: s[1], reverse=True)]
    best = None
    for k in sorted(set(min(k, len(pool)) for k in GRID)):
        cur = list(ranked[:k])
        while len(cur) >= 2:
            mv, idx = vif_max(dd[cur])
            if mv <= 10:
                break
            cur.pop(idx)
        if len(cur) < 2:
            continue
        Xs = StandardScaler().fit_transform(dd[cur])
        m = ElasticNetCV(**ENCV).fit(Xs, y)
        r2 = r2_score(y, m.predict(Xs))
        p = len(cur)
        adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
        if vif_max(dd[cur])[0] < 10 and (best is None or adj > best["adj"]):
            best = dict(feats=cur, p=p, adj=adj, alpha=m.alpha_, l1=m.l1_ratio_, n=n)
    return best


def paired(d, mA, mB, target, label, n_boot=N_BOOT):
    y = d[target].values
    n = len(d)
    XA = StandardScaler().fit_transform(d[mA["feats"]])
    XB = StandardScaler().fit_transform(d[mB["feats"]])
    diffs = []
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        a = ElasticNet(alpha=mA["alpha"], l1_ratio=mA["l1"], max_iter=5000).fit(XA[idx], y[idx])
        b = ElasticNet(alpha=mB["alpha"], l1_ratio=mB["l1"], max_iter=5000).fit(XB[idx], y[idx])
        r2a = r2_score(y[idx], a.predict(XA[idx]))
        r2b = r2_score(y[idx], b.predict(XB[idx]))
        adja = 1 - (1 - r2a) * (n - 1) / (n - mA["p"] - 1)
        adjb = 1 - (1 - r2b) * (n - 1) / (n - mB["p"] - 1)
        diffs.append(adja - adjb)
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"{label}: point diff={mA['adj']-mB['adj']:+.3f}  "
          f"95% CI of dAdjR2 = [{lo:+.3f}, {hi:+.3f}]  P(diff>0)={np.mean(diffs>0):.2f}")


def main():
    d = pd.read_csv(DATA)
    d["mf"] = d[["Content_Reversed", "Structure_Reversed", "Vocabulary_Reversed"]].sum(axis=1)
    pools = {
        "OST": [c for c in d.columns if c.startswith("NLTK")],
        "TERA": [c for c in d.columns if c.startswith("TERA_")],
        "Coh": [c for c in d.columns if c.startswith(COH) and not c.endswith("_Reversed")],
    }
    ost_mf = select(d, pools["OST"], "mf")
    coh_mf = select(d, pools["Coh"], "mf")
    ost_f = select(d, pools["OST"], "Writing_Quality_Sum_Score")
    tera_f = select(d, pools["TERA"], "Writing_Quality_Sum_Score")
    print(f"selected: OST mech-free p={ost_mf['p']} adj={ost_mf['adj']:.3f} | "
          f"Coh mech-free p={coh_mf['p']} adj={coh_mf['adj']:.3f}")
    print(f"          OST full p={ost_f['p']} adj={ost_f['adj']:.3f} | "
          f"TERA full p={tera_f['p']} adj={tera_f['adj']:.3f}\n")
    paired(d, ost_mf, coh_mf, "mf", "MECH-FREE  OST vs Coh-Metrix")
    paired(d, ost_f, tera_f, "Writing_Quality_Sum_Score", "FULL       OST vs T.E.R.A. ")


if __name__ == "__main__":
    main()
