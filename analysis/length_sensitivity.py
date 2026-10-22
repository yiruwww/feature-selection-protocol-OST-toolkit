"""Length-normalization check (Section 3.4; Supplement S4, Table S3).

The seven counts other than word count are re-expressed per 100 words, and the protocol and its
nested cross-validation are re-run and compared with the raw-count model.

    python3 length_sensitivity.py      (about 30 seconds)
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

from protocol import FOLDS, REPEATS, SEED, select

warnings.filterwarnings("ignore")
np.random.seed(42)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv")
TARGET = "Writing_Quality_Sum_Score"
COUNTS = ["error_count", "context_sensitive_count", "polysemy_word",
          "num_complex_sentences", "num_t_units", "adj_noun_pairs", "bigram_count"]


def nested_cv(df, features):
    y = df[TARGET].to_numpy()
    predicted, ks, ps = np.empty((REPEATS, len(df))), [], []
    folds = RepeatedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)
    for i, (train, test) in enumerate(folds.split(df)):
        fold = df.iloc[train]
        _, _, fit = select(fold, features, TARGET)
        scaler = StandardScaler().fit(fold[fit["features"]])
        predicted[i // FOLDS, test] = fit["enet"].predict(scaler.transform(df.iloc[test][fit["features"]]))
        ks.append(fit["k"])
        ps.append(len(fit["features"]))
    r2 = np.array([r2_score(y, p) for p in predicted])
    return r2, pd.Series(ks).value_counts().sort_index(), np.median(ps)


def show(name, r, fit):
    print(f"{name}: top-{fit['k']} -> {len(fit['features'])} features, R2 = {fit['r2']:.3f}, "
          f"adjusted R2 = {fit['adj_r2']:.3f}, max VIF = {fit['max_vif']:.1f}")
    print(f"  top 5 by |r|: {', '.join(f.replace('OST_', '') for f in r.index[:5])}")
    print(f"  removed at the VIF step: {', '.join(f.replace('OST_', '') for f, _ in fit['dropped']) or 'none'}")
    for f, b in sorted(zip(fit["features"], fit["enet"].coef_), key=lambda x: -abs(x[1])):
        print(f"    {f.replace('OST_', ''):<38} beta = {b:+.3f}")


def main():
    df = pd.read_csv(DATA)
    y, wc = df[TARGET], df["OST_word_count"]
    raw = [c for c in df.columns if c.startswith("OST_")]
    integer = [c.replace("OST_", "") for c in raw if (df[c] % 1 == 0).all()]
    print(f"N = {len(df)}; {len(raw)} OST features, {len(integer)} integer counts: {', '.join(integer)}")

    per100 = []
    for c in raw:
        if c.replace("OST_", "") in COUNTS:
            df[c + "_per100"] = df[c] / wc * 100
            per100.append(c + "_per100")
        else:
            per100.append(c)

    print("\nTable S3. r with the total score (raw, per 100 words) and with word count (raw, per 100 words)")
    print(f"{'count':<26}{'raw':>8}{'per100':>8}{'wc raw':>8}{'wc per100':>11}")
    for name in COUNTS:
        c = "OST_" + name
        print(f"{name:<26}{df[c].corr(y):>8.2f}{df[c + '_per100'].corr(y):>8.2f}"
              f"{df[c].corr(wc):>8.2f}{df[c + '_per100'].corr(wc):>11.2f}")
    print(f"word count: M = {wc.mean():.1f}, SD = {wc.std():.1f}, range {wc.min():.0f}-{wc.max():.0f}, "
          f"r with total score = {wc.corr(y):.2f}")

    print()
    r, _, fit = select(df, raw, TARGET)
    show("Raw counts", r, fit)
    r, _, fit = select(df, per100, TARGET)
    show("Per 100 words", r, fit)

    print("\nNested CV (10 folds x 10 repeats), per-100-word pool")
    r2, ks, p = nested_cv(df, per100)
    print(f"R2 = {r2.mean():.3f}, SD = {r2.std():.3f} across repeats (range {r2.min():.3f} to {r2.max():.3f}); "
          f"median {p:.0f} features entering")
    print("folds choosing each k: " + ", ".join(f"top-{k} {n}" for k, n in ks.items()))
    print("raw-count pipeline (c2_nested_cv.py): .267, SD = .038")


if __name__ == "__main__":
    main()
