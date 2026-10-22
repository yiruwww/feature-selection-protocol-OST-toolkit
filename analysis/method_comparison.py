"""The traditional analyses of Tables 3 and 4, checked against the manuscript's values.

Table 3: hierarchical OLS over five feature blocks, with the Belsley condition index as SPSS
reports it. Table 4: manual, stepwise, pure elastic net and hybrid selection; the pure elastic
net's adjusted R2 counts its 27 non-zero coefficients. The 10-fold CV R2 of the submitted version
is printed too; the revision reports symmetric_nested_cv.py instead.

    python3 method_comparison.py
"""

import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f as fdist
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score

from feature_selection import calculate_vif, iterative_vif_removal

warnings.filterwarnings("ignore")
np.random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "data",
                         "Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv")
TARGET = "Writing_Quality_Sum_Score"

df = pd.read_csv(DATA_PATH)
y = df[TARGET]
ost = [c for c in df.columns if c.startswith("OST_")]
N = len(df)
ENCV = dict(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], alphas=np.logspace(-3, 1, 30),
            cv=10, max_iter=5000, random_state=42)


def max_condition_index(feats):
    """Belsley condition index: intercept column included, columns scaled to
    unit Euclidean length (NOT centered)."""
    X = df[feats].values.astype(float)
    X = np.column_stack([np.ones(len(X)), X])
    Xs = X / np.sqrt((X ** 2).sum(axis=0))
    s = np.linalg.svd(Xs, compute_uv=False)
    return float(s.max() / s.min())


def max_vif(feats):
    """Maximum VIF among the entering features (reuses feature_selection VIF)."""
    try:
        return float(calculate_vif(df[feats])["VIF"].max())
    except Exception:
        return np.inf


def cv_r2_ols(feats):
    """10-fold cross-validated R^2 for an OLS fit on standardized features."""
    X = StandardScaler().fit_transform(df[feats])
    return cross_val_score(LinearRegression(), X, y, cv=10, scoring="r2").mean()


def cv_r2_en(feats):
    """10-fold cross-validated R^2 for the ElasticNetCV recipe."""
    X = StandardScaler().fit_transform(df[feats])
    return cross_val_score(ElasticNetCV(**ENCV), X, y, cv=10, scoring="r2").mean()


# Table 3: hierarchical blocks
BLOCKS = [
    ("1 Basic production", ["OST_word_count", "OST_mean_length_t_unit"]),
    ("2 + Error detection", ["OST_error_count"]),
    ("3 + Lexical", ["OST_vocabulary_sophistication", "OST_lexical_diversity", "OST_polysemy_word"]),
    ("4 + Syntactic", ["OST_sentence_type_diversity", "OST_avg_sentence_length", "OST_num_complex_sentences"]),
    ("5 + Advanced", ["OST_context_sensitive_count", "OST_flesch_kincaid_grade_level"]),
]
T3_TARGET = {  # R2, AdjR2, dR2, dF, p(dF), maxCI
    "1 Basic production": (.028, .004, .028, 1.17, .315, 11.3),
    "2 + Error detection": (.332, .307, .304, 36.85, .000, 12.4),
    "3 + Lexical": (.411, .366, .079, 3.51, .019, 63.6),
    "4 + Syntactic": (.483, .421, .072, 3.47, .020, 77.5),
    "5 + Advanced": (.501, .426, .018, 1.30, .278, 89.0),
}

print("=" * 100)
print("TABLE 3  Hierarchical Regression (OLS; cumulative blocks; Belsley condition index)")
print("=" * 100)
print(f"{'Block':<22}{'R2':>7}{'AdjR2':>7}{'dR2':>7}{'dF':>8}{'p(dF)':>8}{'maxCI':>8}   vs manuscript")
cum, prev_r2 = [], 0.0
for name, add in BLOCKS:
    cum = cum + add
    X1 = sm.add_constant(StandardScaler().fit_transform(df[cum]))
    fit = sm.OLS(y.values, X1).fit()
    r2, adj = fit.rsquared, fit.rsquared_adj
    df1, df2 = len(add), N - len(cum) - 1
    dR2 = r2 - prev_r2
    dF = (dR2 / df1) / ((1 - r2) / df2) if (1 - r2) > 0 else np.nan
    p = 1 - fdist.cdf(dF, df1, df2)
    ci = max_condition_index(cum)
    t = T3_TARGET[name]
    ok = abs(round(r2, 3) - t[0]) <= .002 and abs(round(adj, 3) - t[1]) <= .002
    print(f"{name:<22}{r2:>7.3f}{adj:>7.3f}{dR2:>7.3f}{dF:>8.2f}{p:>8.3f}{ci:>8.1f}   "
          f"tgt {t[0]:.3f}/{t[1]:.3f} dF={t[3]} CI={t[5]}  [{'MATCH' if ok else 'DEVIATION'}]")
    prev_r2 = r2

# Table 4: method comparison
print("\n" + "=" * 100)
print("TABLE 4  Feature-selection method comparison")
print("=" * 100)

# (a) Manual hierarchical = block-5 (11 features), OLS
manual_feats = [f for _, add in BLOCKS for f in add]
Xm = sm.add_constant(StandardScaler().fit_transform(df[manual_feats]))
fm = sm.OLS(y.values, Xm).fit()
manual = dict(name="Manual hierarchical", p=len(manual_feats), r2=fm.rsquared, adj=fm.rsquared_adj,
              vif=max_vif(manual_feats), cv=cv_r2_ols(manual_feats))


# (b) Traditional stepwise (forward/backward by p-value, standardized)
def stepwise(feats, y, enter=.05, drop=.10):
    Xall = pd.DataFrame(StandardScaler().fit_transform(df[feats]), columns=feats)
    included = []
    while True:
        changed = False
        excluded = [f for f in feats if f not in included]
        pvals = {f: sm.OLS(y.values, sm.add_constant(Xall[included + [f]])).fit().pvalues[f]
                 for f in excluded}
        if pvals:
            best = min(pvals, key=pvals.get)
            if pvals[best] < enter:
                included.append(best); changed = True
        if included:
            m = sm.OLS(y.values, sm.add_constant(Xall[included])).fit()
            pv = m.pvalues.drop("const")
            if pv.max() > drop:
                included.remove(pv.idxmax()); changed = True
        if not changed:
            break
    return included


sw_feats = stepwise(ost, y)
Xsw = sm.add_constant(StandardScaler().fit_transform(df[sw_feats]))
fsw = sm.OLS(y.values, Xsw).fit()
stepwise_r = dict(name="Traditional stepwise", p=len(sw_feats), r2=fsw.rsquared, adj=fsw.rsquared_adj,
                  vif=max_vif(sw_feats), cv=cv_r2_ols(sw_feats),
                  feats=[f.replace("OST_", "") for f in sw_feats])

# (c) Pure elastic net on all 30. Adj R^2 uses p = number of features (27),
# i.e. every feature the penalized fit did not zero out.
Xall = StandardScaler().fit_transform(df[ost])
en = ElasticNetCV(**ENCV).fit(Xall, y.values)
nz = int(np.sum(np.abs(en.coef_) > 1e-10))
r2_en = r2_score(y.values, en.predict(Xall))
adj_en = 1 - (1 - r2_en) * (N - 1) / (N - nz - 1)      # p = 27 features
pure = dict(name="Pure elastic net", p=nz, r2=r2_en, adj=adj_en, vif=max_vif(ost),
            cv=cv_r2_en(ost), alpha=en.alpha_, l1=en.l1_ratio_)

# (d) Two-stage hybrid = full model (top-15 -> VIF < 10 -> ElasticNetCV)
corr = sorted(ost, key=lambda f: abs(df[f].corr(y)), reverse=True)
hyb_feats, _ = iterative_vif_removal(df, corr[:15].copy(), 10)
Xh = StandardScaler().fit_transform(df[hyb_feats])
eh = ElasticNetCV(**ENCV).fit(Xh, y.values)
r2_h = r2_score(y.values, eh.predict(Xh))
adj_h = 1 - (1 - r2_h) * (N - 1) / (N - len(hyb_feats) - 1)
hybrid = dict(name="Two-stage hybrid", p=len(hyb_feats), r2=r2_h, adj=adj_h,
              vif=max_vif(hyb_feats), cv=cv_r2_en(hyb_feats))

T4_TARGET = {  # p, R2, AdjR2, maxVIF, cv
    "Manual hierarchical":  (11, .501, .426, 13.0, .144),
    "Traditional stepwise": (4,  .464, .438, 1.2,  .246),
    "Pure elastic net":     (27, .541, .323, np.inf, .143),
    "Two-stage hybrid":     (13, .511, .421, 4.1,  .257),
}
print(f"{'Method':<22}{'p':>4}{'R2':>8}{'AdjR2':>8}{'maxVIF':>9}{'CV_R2':>8}   vs target (p,R2,Adj,VIF; CV as submitted)")
for r in [manual, stepwise_r, pure, hybrid]:
    t = T4_TARGET[r["name"]]
    vif_ok = (not np.isfinite(t[3]) and not np.isfinite(r["vif"])) or \
             (np.isfinite(t[3]) and abs(round(r["vif"], 1) - t[3]) <= .2)
    ok = (r["p"] == t[0] and abs(round(r["r2"], 3) - t[1]) <= .003
          and abs(round(r["adj"], 3) - t[2]) <= .003 and vif_ok
          and abs(round(r["cv"], 3) - t[4]) <= .003)
    vif_str = f"{r['vif']:.1f}" if np.isfinite(r["vif"]) else "inf"
    t_vif = f"{t[3]:.1f}" if np.isfinite(t[3]) else "inf"
    print(f"{r['name']:<22}{r['p']:>4}{r['r2']:>8.3f}{r['adj']:>8.3f}{vif_str:>9}{r['cv']:>8.3f}   "
          f"tgt {t[0]},{t[1]:.3f},{t[2]:.3f},VIF={t_vif},CV={t[4]:.3f}  [{'MATCH' if ok else 'DEVIATION'}]")

print(f"\n  stepwise selected features: {stepwise_r['feats']}")
print(f"  pure-EN: alpha={pure['alpha']:.3f}, l1={pure['l1']:.2f}, nonzero features p={pure['p']} "
      f"(Adj R^2 uses p=27)")
raw = np.column_stack([np.ones(N), df[ost].values.astype(float)])
n_high = int((calculate_vif(df[ost])["VIF"] > 10).sum())
print(f"  all 30 OST features: {n_high} with VIF > 10; condition number of the raw design "
      f"(intercept included, unscaled) = {np.linalg.cond(raw):.2e}  (Section 2.4: > 10^11; Table 4 note: 14)")
