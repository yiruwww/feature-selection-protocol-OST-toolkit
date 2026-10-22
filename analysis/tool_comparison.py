"""Five-tool comparison (Table 5): each tool's features go through the same protocol.

The LCA columns come from the Spring and Johnson (2022) code, run locally with spaCy counts.

    python3 tool_comparison.py
"""

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

from feature_selection import calculate_vif, iterative_vif_removal

warnings.filterwarnings("ignore")
np.random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "data", "tool_comparison_dataset.csv")
TARGET = "Writing_Quality_Sum_Score"
GRID = [5, 10, 15, 20, 25]

# ElasticNetCV hyper-grid (identical to feature_selection.py)
ENCV = dict(
    l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
    alphas=np.logspace(-3, 1, 30),
    cv=10,
    max_iter=5000,
    random_state=42,
)

# Coh-Metrix column prefixes (standard Coh-Metrix 3.0 index families)
COHMETRIX_PREFIXES = ["DES", "PCN", "PCR", "PC", "CN", "SM", "SYN", "DR", "CO", "REF", "LD"]


def tool_columns(df):
    """Return the raw feature columns for each of the five tools."""
    cols = list(df.columns)
    return {
        "OST":        [c for c in cols if c.startswith("NLTK")],
        "T.E.R.A.":   [c for c in cols if c.startswith("TERA_")],
        "Coh-Metrix": [c for c in cols if any(c.startswith(p) for p in COHMETRIX_PREFIXES)],
        "L2SCA":      [c for c in cols if c.startswith("SCA_")],
        "LCA":        [c for c in cols if c.startswith("LCA_")],
    }


def rank_by_corr(df, features, y):
    """Rank features by descending |Pearson r| with the target."""
    scored = [(f, abs(df[f].corr(y))) for f in features if pd.notna(df[f].corr(y))]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [f for f, _ in scored]


def fit_config(df, feats, y):
    """Fit ElasticNetCV on `feats` (complete cases) and return summary stats."""
    X = df[feats].dropna()
    yv = y.loc[X.index]
    X_scaled = StandardScaler().fit_transform(X)
    model = ElasticNetCV(**ENCV).fit(X_scaled, yv)
    y_pred = model.predict(X_scaled)
    n, p = len(yv), len(feats)
    r2 = r2_score(yv, y_pred)
    adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    mse = mean_squared_error(yv, y_pred)
    return dict(
        feats=list(feats), n=n, p=p,
        n_nonzero=int(np.sum(np.abs(model.coef_) > 1e-10)),
        r2=r2, adj=adj,
        aic=n * np.log(mse) + 2 * p, bic=n * np.log(mse) + p * np.log(n),
        max_vif=float(calculate_vif(X)["VIF"].max()),
        alpha=float(model.alpha_), l1=float(model.l1_ratio_),
    )


def select_tool(df, pool, y):
    """Screen the grid, apply iterative VIF < 10, pick best Adj R^2."""
    df = df.dropna(subset=pool)
    y = y.loc[df.index]
    ranked = rank_by_corr(df, pool, y)
    ks = sorted(set(min(k, len(pool)) for k in GRID))
    cands = []
    for k in ks:
        feats_k, _ = iterative_vif_removal(df, ranked[:k].copy(), threshold=10)
        if len(feats_k) < 2:
            continue
        res = fit_config(df, feats_k, y)
        res["k"] = k
        cands.append(res)
    valid = [c for c in cands if c["max_vif"] < 10]
    valid.sort(key=lambda c: (-c["adj"], c["p"]))
    win = valid[0]
    win["total"] = len(pool)
    return win


# Published Table 5 targets: (entering, R2, AdjR2)
TARGETS = {
    "OST":        (13, 0.511, 0.421),
    "T.E.R.A.":   (5,  0.162, 0.109),
    "Coh-Metrix": (5,  0.150, 0.096),
    "L2SCA":      (7,  0.104, 0.022),
    "LCA":        (4,  0.085, 0.039),
}


def main():
    df = pd.read_csv(DATA_PATH).replace(r"^\s*$", np.nan, regex=True)
    meta = {"participant_id", "Primary_Language", TARGET}
    for c in df.columns:
        if c not in meta:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    y = df[TARGET]
    tools = tool_columns(df)

    print("=" * 92)
    print(f"TOOL COMPARISON  (N = {len(df)})  -- Table 5")
    print("=" * 92)

    results = {}
    for tool, pool in tools.items():
        results[tool] = select_tool(df, pool, y)

    header = (f"{'Tool':<13}{'Sel/Total':>10}{'n':>5}{'R2':>8}{'AdjR2':>8}"
              f"{'AIC':>9}{'BIC':>9}   {'vs Table 5':<12}")
    print("\n" + header)
    print("-" * len(header))

    all_match = True
    for tool in tools:
        r = results[tool]
        t_ent, t_r2, t_adj = TARGETS[tool]
        match = (r["p"] == t_ent
                 and round(r["r2"], 3) == t_r2
                 and round(r["adj"], 3) == t_adj)
        all_match = all_match and match
        flag = "MATCH" if match else "DEVIATION"
        sel = f"{r['p']}/{r['total']}"
        print(f"{tool:<13}{sel:>10}{r['n']:>5}{r['r2']:>8.3f}"
              f"{r['adj']:>8.3f}{r['aic']:>9.1f}{r['bic']:>9.1f}   {flag:<12}")

    print("\nTarget (Table 5):")
    for tool, (t_ent, t_r2, t_adj) in TARGETS.items():
        print(f"{tool:<13}{f'{t_ent}/{len(tools[tool])}':>10}{'':>5}{t_r2:>8.3f}{t_adj:>8.3f}")

    out_path = os.path.join(HERE, "tool_comparison_results.csv")
    rows = [dict(Tool=t, N=r["n"], Total_features=r["total"], Entering=r["p"],
                 Nonzero_coef=r["n_nonzero"], R2=round(r["r2"], 3),
                 Adj_R2=round(r["adj"], 3), AIC=round(r["aic"], 1),
                 BIC=round(r["bic"], 1), alpha=round(r["alpha"], 4),
                 l1_ratio=round(r["l1"], 2))
            for t, r in results.items()]
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved results table -> {out_path}")

    print("\n" + "=" * 92)
    if all_match:
        print("RESULT: All 5 rows reproduce Table 5 to published rounding. [PASS]")
    else:
        print("RESULT: One or more rows DEVIATE from Table 5. [SEE ABOVE]")
    print("=" * 92)
    return all_match


if __name__ == "__main__":
    main()
