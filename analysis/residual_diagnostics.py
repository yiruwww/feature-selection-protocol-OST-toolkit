"""Residual checks of the selected 13-feature model (Section 3.4).

Cook's distance needs a least-squares fit, so it comes from an OLS refit of the same
standardized features.

    python3 residual_diagnostics.py
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan

from protocol import select

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "data", "Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv")
TARGET = "Writing_Quality_Sum_Score"

df = pd.read_csv(DATA_PATH)
_, _, fit = select(df, [c for c in df.columns if c.startswith("OST_")], TARGET)
X, y = fit["X"], df[TARGET].to_numpy(dtype=float)
n, p = X.shape
print(f"Selected model: top-{fit['k']} -> {p} features, R2 = {fit['r2']:.3f}, "
      f"adjusted R2 = {fit['adj_r2']:.3f}")

fitted = fit["enet"].predict(X)
res = y - fitted
exog = sm.add_constant(X)

W, p_w = stats.shapiro(res)
lm, p_lm = het_breuschpagan(res, exog)[:2]
r, p_r = stats.pearsonr(np.abs(res), fitted)
low = fitted < np.median(fitted)
z = res / res.std()

print("\nPenalized fit")
print(f"  Shapiro-Wilk W = {W:.3f}, p = {p_w:.3f}")
print(f"  Breusch-Pagan (Koenker LM) chi2({p}) = {lm:.2f}, p = {p_lm:.3f}")
print(f"  r(|residual|, fitted) = {r:.2f}, p = {p_r:.3f}")
print(f"  residual SD: {res[low].std(ddof=1):.2f} below the median fitted value, "
      f"{res[~low].std(ddof=1):.2f} at or above it")
print(f"  largest |residual / SD| = {np.abs(z).max():.2f}; cases above 3: {int((np.abs(z) > 3).sum())}")

ols = sm.OLS(y, exog).fit()
cook = ols.get_influence().cooks_distance[0]
print(f"\nOLS refit of the same {p} features (R2 = {ols.rsquared:.3f})")
print(f"  largest Cook's distance = {cook.max():.2f}")
print(f"  cases above 4/n = {4 / n:.3f}: {int((cook > 4 / n).sum())}; above 1: {int((cook > 1).sum())}")
