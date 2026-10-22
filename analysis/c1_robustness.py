"""Mechanics-free column of Table 5 and the error-count ablation (Section 3.5).

Runs the protocol on OST with and without error_count, and on all five tools against the full
criterion and against Content + Structure + Vocabulary.

    python3 c1_robustness.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

np.random.seed(42)
HERE = os.path.dirname(os.path.abspath(__file__))
ENCV = dict(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], alphas=np.logspace(-3, 1, 30),
            cv=10, max_iter=5000, random_state=42)
GRID = (5, 10, 15, 20, 25)
COH_PREFIXES = ("DES", "PCN", "PCR", "PC", "CN", "SM", "SYN", "DR", "CO", "REF", "LD")


def calculate_vif(X):
    Xs = StandardScaler().fit_transform(X)
    rows = []
    for i in range(Xs.shape[1]):
        try:
            v = variance_inflation_factor(Xs, i)
            v = v if np.isfinite(v) and v < 1e10 else np.inf
        except Exception:
            v = np.inf
        rows.append({"feature": X.columns[i], "VIF": v})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


def iterative_vif_removal(df, features, threshold=10):
    current = list(features)
    while True:
        X = df[current].dropna()
        if X.shape[1] < 2:
            break
        vif = calculate_vif(X)
        if vif.iloc[0]["VIF"] <= threshold:
            break
        current.remove(vif.iloc[0]["feature"])
    return current


def protocol(df, pool, target):
    """Return (n_features, adjusted R2, n) of the best VIF < 10 configuration in the grid.

    Features with undefined correlation are left out of the ranking, and the grid is capped at
    the pool size, as in the main analysis.
    """
    d = df.dropna(subset=pool)
    y = d[target]
    n = len(d)
    scored = [(f, abs(d[f].corr(y))) for f in pool]
    ranked = [f for f, r in sorted([s for s in scored if pd.notna(s[1])],
                                   key=lambda s: s[1], reverse=True)]
    best = None
    for k in sorted(set(min(k, len(pool)) for k in GRID)):
        feats = iterative_vif_removal(d, ranked[:k])
        if len(feats) < 2:
            continue
        Xs = StandardScaler().fit_transform(d[feats])
        model = ElasticNetCV(**ENCV).fit(Xs, y)
        r2 = r2_score(y, model.predict(Xs))
        p = len(feats)
        adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
        if calculate_vif(d[feats])["VIF"].max() < 10 and (best is None or adj > best[1]):
            best = (p, adj, n)
    return best


def main():
    df = pd.read_csv(os.path.join(HERE, "..", "data", "c1_robustness_dataset.csv"))
    tools = {
        "OST": [c for c in df.columns if c.startswith("NLTK")],
        "T.E.R.A.": [c for c in df.columns if c.startswith("TERA_")],
        "Coh-Metrix": [c for c in df.columns if c.startswith(COH_PREFIXES)
                       and not c.endswith("_Reversed") and c != "Writing_Quality_Sum_Score"],
        "L2SCA": [c for c in df.columns if c.startswith("SCA_")],
        "LCA": [c for c in df.columns if c.startswith("LCA_")],
    }
    df["crit_full"] = df["Writing_Quality_Sum_Score"]
    df["crit_mechfree"] = df[["Content_Reversed", "Structure_Reversed", "Vocabulary_Reversed"]].sum(axis=1)
    ost = tools["OST"]
    ost_no_err = [c for c in ost if c != "NLTK_error_count"]

    print("=" * 64)
    print("A. Error-module ablation (full 6-dimension criterion)")
    print("=" * 64)
    a_full = protocol(df, ost, "crit_full")
    a_abl = protocol(df, ost_no_err, "crit_full")
    print(f"  OST with error_count : {a_full[0]} feat, Adj R2 = {a_full[1]:.3f}")
    print(f"  OST without error    : {a_abl[0]} feat, Adj R2 = {a_abl[1]:.3f}   (drop {a_abl[1]-a_full[1]:+.3f})")
    print(f"  error_count corr with mechanics (Sent+Punc+Spell) vs content (Cont+Struct+Vocab):")
    mech = df[["Sentences_Reversed", "Punctuation_Reversed", "Spelling_Reversed"]].sum(axis=1)
    print(f"    r(error, mechanics) = {df['NLTK_error_count'].corr(mech):+.3f} ; "
          f"r(error, content) = {df['NLTK_error_count'].corr(df['crit_mechfree']):+.3f}")

    print("\n" + "=" * 64)
    print("B. OST under the mechanics-free criterion (Content+Structure+Vocabulary)")
    print("=" * 64)
    b_full = protocol(df, ost, "crit_mechfree")
    b_abl = protocol(df, ost_no_err, "crit_mechfree")
    print(f"  OST with error_count : {b_full[0]} feat, Adj R2 = {b_full[1]:.3f}")
    print(f"  OST without error    : {b_abl[0]} feat, Adj R2 = {b_abl[1]:.3f}   (error adds {b_full[1]-b_abl[1]:+.3f})")

    print("\n" + "=" * 64)
    print("C. All five tools: full vs mechanics-free criterion")
    print("=" * 64)
    print(f"  {'Tool':<12}{'Full Adj R2':>14}{'Mech-free Adj R2':>18}")
    r = {}
    for t, pool in tools.items():
        f = protocol(df, pool, "crit_full")
        mf = protocol(df, pool, "crit_mechfree")
        r[t] = (f, mf)
        print(f"  {t:<12}{f[1]:>14.3f}{mf[1]:>18.3f}")
    best_spec_full = max(r[t][0][1] for t in r if t != "OST")
    best_spec_mf = max(r[t][1][1] for t in r if t != "OST")
    print(f"\n  OST vs best specialized tool:")
    print(f"    full criterion      : OST {r['OST'][0][1]:.3f} vs {best_spec_full:.3f}  (margin {r['OST'][0][1]-best_spec_full:+.3f})")
    print(f"    mechanics-free      : OST {r['OST'][1][1]:.3f} vs {best_spec_mf:.3f}  (margin {r['OST'][1][1]-best_spec_mf:+.3f})")


if __name__ == "__main__":
    main()
