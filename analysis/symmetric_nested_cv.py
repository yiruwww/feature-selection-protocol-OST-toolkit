"""Nested cross-validation of the four selection approaches on the same folds (Table 4, Section 3.3).

Each approach repeats its own rule in every training fold (10 folds x 10 repeats, seed 42):
manual uses the 11 features of the Table 3 blocks; stepwise enters at p < .05 and removes at
p > .10; pure elastic net uses all 30 features; hybrid is protocol.select.

    python3 symmetric_nested_cv.py
"""
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

from protocol import ENET, select

warnings.filterwarnings("ignore")
np.random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "data",
                         "Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv")
TARGET = "Writing_Quality_Sum_Score"
N_SPLITS, N_REPEATS = 10, 10
MANUAL = ["OST_word_count", "OST_mean_length_t_unit", "OST_error_count",
          "OST_vocabulary_sophistication", "OST_lexical_diversity", "OST_polysemy_word",
          "OST_sentence_type_diversity", "OST_avg_sentence_length",
          "OST_num_complex_sentences", "OST_context_sensitive_count",
          "OST_flesch_kincaid_grade_level"]
TARGETS = {  # Table 4: nested R^2 mean, SD
    "Manual hierarchical": (.314, .037),
    "Traditional stepwise": (.234, .058),
    "Pure elastic net": (.253, .050),
    "Two-stage hybrid": (.267, .038),
}


def stepwise(Z, y, enter=.05, drop=.10):
    """Column indices kept by forward-backward selection on OLS p values."""
    ones = np.ones(len(y))
    included = []
    while True:
        changed = False
        pvals = {}
        for j in range(Z.shape[1]):
            if j not in included:
                p = sm.OLS(y, np.column_stack([ones, Z[:, included + [j]]])).fit().pvalues[-1]
                if np.isfinite(p):
                    pvals[j] = p
        if pvals:
            best = min(pvals, key=pvals.get)
            if pvals[best] < enter:
                included.append(best)
                changed = True
        if included:
            pv = sm.OLS(y, np.column_stack([ones, Z[:, included]])).fit().pvalues[1:]
            if pv.max() > drop:
                included.pop(int(np.argmax(pv)))
                changed = True
        if not changed:
            return included


def fit_scaled(model, train, feats):
    return feats, model.fit(StandardScaler().fit_transform(train[feats]), train[TARGET].values)


def fit_manual(train, pool):
    return fit_scaled(LinearRegression(), train, MANUAL)


def fit_stepwise(train, pool):
    Z = StandardScaler().fit_transform(train[pool])
    feats = [pool[j] for j in stepwise(Z, train[TARGET].values)]
    return fit_scaled(LinearRegression(), train, feats)


def fit_pure_en(train, pool):
    return fit_scaled(ElasticNetCV(cv=10, **ENET), train, pool)


def fit_hybrid(train, pool):
    _, _, fit = select(train, pool, TARGET)
    return fit["features"], fit["enet"]


def nested_r2(df, pool, fitter, folds):
    """Out-of-fold R^2 per repeat for one approach; each fitter returns its
    features and a model fit on the training fold's z-scores."""
    y = df[TARGET].values
    preds = np.empty((N_REPEATS, len(df)))
    for i, (tr, te) in enumerate(folds):
        train = df.iloc[tr]
        feats, model = fitter(train, pool)
        scaler = StandardScaler().fit(train[feats])
        preds[i // N_SPLITS, te] = model.predict(scaler.transform(df.iloc[te][feats]))
    return np.array([r2_score(y, p) for p in preds])


def main():
    df = pd.read_csv(DATA_PATH)
    pool = [c for c in df.columns if c.startswith("OST_")]
    folds = list(RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                               random_state=42).split(df))
    print(f"Nested CV, {N_SPLITS} folds x {N_REPEATS} repeats, same folds for every approach "
          f"(N = {len(df)}, {len(pool)} OST features)")
    print(f"{'Approach':<22}{'M':>7}{'SD':>7}{'min':>7}{'max':>7}   Table 4")
    fitters = [("Manual hierarchical", fit_manual), ("Traditional stepwise", fit_stepwise),
               ("Pure elastic net", fit_pure_en), ("Two-stage hybrid", fit_hybrid)]
    for name, fitter in fitters:
        r2 = nested_r2(df, pool, fitter, folds)
        m, sd = TARGETS[name]
        ok = f"{r2.mean():.3f}" == f"{m:.3f}" and f"{r2.std():.3f}" == f"{sd:.3f}"
        print(f"{name:<22}{r2.mean():>7.3f}{r2.std():>7.3f}{r2.min():>7.3f}{r2.max():>7.3f}   "
              f"{m:.3f} +/- {sd:.3f}  [{'MATCH' if ok else 'DEVIATION'}]")


if __name__ == "__main__":
    main()
