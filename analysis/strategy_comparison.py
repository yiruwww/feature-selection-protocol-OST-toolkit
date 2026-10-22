"""Every configuration of the protocol on the OST features (Table S2).

    python3 strategy_comparison.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_squared_error

from feature_selection import calculate_vif, iterative_vif_removal

np.random.seed(42)

ENCV = dict(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
            alphas=np.logspace(-3, 1, 30), cv=10, max_iter=5000, random_state=42)


def evaluate(df, features, y):
    """Fit ElasticNetCV on `features` and return summary statistics."""
    X = df[features]
    X_scaled = StandardScaler().fit_transform(X)
    model = ElasticNetCV(**ENCV)
    model.fit(X_scaled, y)
    y_pred = model.predict(X_scaled)
    r2 = r2_score(y, y_pred)
    n, p = len(y), len(features)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    mse = mean_squared_error(y, y_pred)
    cv = cross_val_score(model, X_scaled, y, cv=10, scoring='r2')
    vif = calculate_vif(X)
    return {
        'N_input': p,
        'N_selected': int(np.sum(np.abs(model.coef_) > 1e-8)),
        'R2': round(r2, 3),
        'Adj_R2': round(adj_r2, 3),
        'AIC': round(n * np.log(mse) + 2 * p, 1),
        'BIC': round(n * np.log(mse) + p * np.log(n), 1),
        'CV_R2_mean': round(cv.mean(), 3),
        'CV_R2_SD': round(cv.std(), 3),
        'max_VIF': round(float(vif['VIF'].max()), 2),
        'alpha': round(float(model.alpha_), 3),
        'l1_ratio': float(model.l1_ratio_),
    }


def corr_removal(df, features, y, tau):
    """Greedy correlation-based removal: keep features ordered by |r| with y,
    dropping any whose |r| with an already-kept feature exceeds tau."""
    corr_y = {f: abs(df[f].corr(y)) for f in features}
    kept = []
    for f in sorted(features, key=lambda c: corr_y[c], reverse=True):
        if all(abs(df[f].corr(df[k])) <= tau for k in kept):
            kept.append(f)
    return kept


def main():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data',
                             'Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv')
    df = pd.read_csv(data_path)
    y = df['Writing_Quality_Sum_Score']
    ost = [c for c in df.columns if c.startswith('OST_')]

    rows = []

    def add(strategy, label, features):
        rows.append({'Strategy': strategy, 'Configuration': label, **evaluate(df, features, y)})

    # Reference: all features, no selection
    add('Reference', 'All features', ost)

    # Strategy 1: VIF-only thresholds
    for thr in (5, 10, 20, 30):
        feats, _ = iterative_vif_removal(df, ost.copy(), threshold=thr)
        add('S1: VIF-only', f'VIF < {thr}', feats)

    # Strategy 2: correlation-based removal
    for tau in (0.70, 0.80):
        add('S2: Correlation removal', f'|r| > {tau:.2f}', corr_removal(df, ost, y, tau))

    # Strategy 3: top-k by |correlation| then VIF < 10. The pre-specified grid is
    # {5, 10, 15, 20, 25}; k = 8 and k = 13 are printed for context and cannot be chosen.
    PRESPECIFIED_GRID = (5, 10, 15, 20, 25)
    OFF_GRID = (8, 13)
    ranked = sorted(ost, key=lambda f: abs(df[f].corr(y)), reverse=True)
    for k in sorted(PRESPECIFIED_GRID + OFF_GRID):
        feats, _ = iterative_vif_removal(df, ranked[:k].copy(), threshold=10)
        if k in OFF_GRID:
            label = f'Top {k} -> VIF<10 [OUTSIDE pre-specified grid]'
        else:
            label = f'Top {k} -> VIF<10'
        add('S3: Top-k + VIF<10', label, feats)

    table = pd.DataFrame(rows)
    out_path = os.path.join(os.path.dirname(__file__), 'table_s2_strategy_comparison.csv')
    table.to_csv(out_path, index=False)
    print(table.to_string(index=False))

    # only configurations inside the pre-specified grid can be chosen
    eligible = table[(table['max_VIF'] < 10)
                     & (~table['Configuration'].str.contains('OUTSIDE'))]
    eligible = eligible.sort_values(['Adj_R2', 'N_input'], ascending=[False, True])
    print('\nEligible configurations (all VIF < 10, within pre-specified grid), '
          'ranked by Adjusted R-squared:')
    print(eligible[['Configuration', 'N_input', 'Adj_R2', 'CV_R2_mean', 'CV_R2_SD']]
          .to_string(index=False))
    winner = eligible.iloc[0]
    print(f"\nWinner: {winner['Configuration']}  "
          f"({winner['N_input']} features entering, {winner['N_selected']} nonzero; "
          f"Adj R-squared = {winner['Adj_R2']:.3f})")


if __name__ == '__main__':
    main()
