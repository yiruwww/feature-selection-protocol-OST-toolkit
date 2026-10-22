"""The selection protocol of Figure 1, for your own texts or for any feature table.

    python protocol.py --data my_data/data.csv             columns: text_id, text, score
    python protocol.py --features table.csv --outcome y    a feature table from any tool

Prints one section per box of the figure and saves the report, the fit at each k and the
chosen model in --out (default: results/<date_time>). The settings are the constants below.
"""
import argparse
import logging
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

GRID = (5, 10, 15, 20, 25)        # Step 3: screening depths k
VIF_LIMIT = 10                    # Step 4
ENET = dict(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], alphas=np.logspace(-3, 1, 30), max_iter=5000, random_state=42)
TUNING_FOLDS = 10                 # Step 5
RESAMPLES, BETA_CUT = 1000, 0.05  # bootstrap check; the cut is in outcome points (--beta-cut)
FOLDS, REPEATS = 10, 10           # nested cross-validation
SEED = 42

log = logging.getLogger("protocol")   # its own logger, so that other libraries stay out of the report
say = log.info


def vif(X):
    """VIF of each column, largest first. A column the others reproduce exactly gets inf."""
    Z = StandardScaler().fit_transform(X)
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")   # statsmodels warns for every collinear column; those get inf below
        v = pd.Series([variance_inflation_factor(Z, i) for i in range(Z.shape[1])], index=X.columns)
    # mergesort keeps tied (infinite) VIFs in column order
    return v.where(v < 1e10, np.inf).sort_values(ascending=False, kind="mergesort")


def drop_collinear(df, features):
    """Step 4: drop the feature with the largest VIF until none is above the limit."""
    kept, dropped = list(features), []
    while len(kept) > 1:
        v = vif(df[kept])
        if v.iloc[0] <= VIF_LIMIT:
            break
        dropped.append((v.index[0], v.iloc[0]))
        kept.remove(v.index[0])
    return kept, dropped


def select(df, features, outcome):
    """Steps 3-6 on a complete table: r of each feature (strongest first), the fit at each k, the chosen fit."""
    y, n = df[outcome], len(df)
    r = pd.Series({f: df[f].corr(y) for f in features})
    r = r[r.abs().sort_values(ascending=False, kind="mergesort").index]
    fits = []
    for k in sorted({min(k, len(features)) for k in GRID}):
        kept, dropped = drop_collinear(df, r.index[:k])
        p = len(kept)
        if p < 2 or n - p - 1 < 1:
            continue
        X = StandardScaler().fit_transform(df[kept])
        enet = ElasticNetCV(cv=min(TUNING_FOLDS, n), **ENET).fit(X, y)   # nested folds can hold fewer rows
        r2 = r2_score(y, enet.predict(X))
        fits.append(dict(k=k, features=kept, dropped=dropped, X=X, enet=enet, r2=r2,
                         adj_r2=1 - (1 - r2) * (n - 1) / (n - p - 1), max_vif=vif(df[kept]).iloc[0]))
    eligible = [f for f in fits if f["max_vif"] < VIF_LIMIT]
    return r, fits, min(eligible, key=lambda f: (-f["adj_r2"], len(f["features"])))


def clean(table, features, outcome):
    """Step 2: numbers only, complete rows, and features that vary."""
    numeric = {c: pd.to_numeric(table[c], errors="coerce") for c in features + [outcome]}
    df = table.assign(**numeric).dropna(subset=features + [outcome])
    return df, [f for f in features if df[f].nunique() > 1]


def bootstrap(fit, y, cut=BETA_CUT):
    """Refit the chosen model in resamples of the rows: share with |beta| above the cut, and R2 interval."""
    X, enet = fit["X"], fit["enet"]
    above, r2 = np.zeros(X.shape[1]), []
    for _ in range(RESAMPLES):
        i = np.random.choice(len(y), len(y), replace=True)
        m = ElasticNet(alpha=enet.alpha_, l1_ratio=enet.l1_ratio_, max_iter=5000).fit(X[i], y.iloc[i])
        above += np.abs(m.coef_) > cut
        r2.append(r2_score(y.iloc[i], m.predict(X[i])))
    return above / RESAMPLES, np.percentile(r2, [2.5, 97.5])


def nested_cv(df, features, outcome):
    """Repeat Steps 2-6 in each training fold and predict the held-out texts."""
    y = df[outcome].to_numpy()
    predicted, chosen_k = np.empty((REPEATS, len(df))), []
    folds = RepeatedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)
    for i, (train, test) in enumerate(folds.split(df)):
        fold = df.iloc[train]
        _, _, fit = select(fold, [f for f in features if fold[f].nunique() > 1], outcome)
        scaler = StandardScaler().fit(fold[fit["features"]])
        predicted[i // FOLDS, test] = fit["enet"].predict(scaler.transform(df.iloc[test][fit["features"]]))
        chosen_k.append(fit["k"])
    return np.array([r2_score(y, p) for p in predicted]), pd.Series(chosen_k).value_counts().sort_index()


def extract(table, outcome):
    """Step 1: one row of toolkit features per text."""
    missing = {"text_id", "text", outcome} - set(table.columns)
    if missing:
        sys.exit(f"The data table needs the columns text_id, text and {outcome}. Not found: {', '.join(sorted(missing))}")
    texts = table.dropna(subset=["text"]).reset_index(drop=True)
    skipped = len(table) - len(texts)
    say("\nStep 1. Extract features")
    say(f"  {len(texts)} texts" + (f" ({skipped} rows without text left out)" if skipped else ""))
    from ost_writing import FeatureExtractor   # here, so that --features runs without spaCy and Java
    features = FeatureExtractor().extract_batch(texts["text"].str.strip().tolist())
    return pd.concat([texts[["text_id", outcome]], features], axis=1)


def run(table, features, outcome, out, beta_cut=BETA_CUT):
    """Steps 2-6 and the two checks on a feature table; writes grid.csv and model.csv."""
    np.random.seed(SEED)
    df, varying = clean(table, features, outcome)
    constant, features = len(features) - len(varying), varying
    y, n = df[outcome], len(df)

    say("\nStep 2. Clean the feature table")
    say(f"  {n} texts, {len(features)} features"
        f" ({len(table) - n} incomplete rows and {constant} constant columns dropped)")
    say(f"  {outcome}: M = {y.mean():.2f}, SD = {y.std():.2f}, range {y.min():g} to {y.max():g}")
    if n < FOLDS:
        sys.exit(f"The protocol needs at least {FOLDS} complete texts.")

    r, fits, best = select(df, features, outcome)

    say("\nStep 3. Screen by correlation (r with the outcome, strongest first)")
    for i, (f, value) in enumerate(r.items(), 1):
        say(f"  {i:2d}. {f:36s} {value:+.3f}")

    say(f"\nStep 4. Remove collinear features (drop the largest VIF until all are below {VIF_LIMIT})")
    for fit in fits:
        dropped = ", ".join(f"{f} (VIF {v:.1f})" for f, v in fit["dropped"]) or "none"
        say(f"  top {fit['k']:2d}: dropped {dropped}; {len(fit['features'])} remain")

    say(f"\nStep 5. Fit the elastic net (tuned by {TUNING_FOLDS}-fold cross-validation)")
    grid = pd.DataFrame([dict(k=fit["k"], features_entering=len(fit["features"]),
                              nonzero=int((np.abs(fit["enet"].coef_) > 1e-8).sum()), R2=fit["r2"], adj_R2=fit["adj_r2"],
                              alpha=fit["enet"].alpha_, l1_ratio=fit["enet"].l1_ratio_, max_VIF=fit["max_vif"],
                              features=" ".join(fit["features"])) for fit in fits]).round(3)
    for row in grid.itertuples():
        say(f"  top {row.k:2d}: {row.features_entering:2d} features enter, {row.nonzero:2d} non-zero;"
            f" alpha = {row.alpha:.3f}, l1_ratio = {row.l1_ratio:.1f}; R2 = {row.R2:.3f}, adjusted R2 = {row.adj_R2:.3f}")

    say("\nStep 6. Choose the model (highest adjusted R2)")
    say(f"  k = {best['k']}: {len(best['features'])} features, R2 = {best['r2']:.3f}, adjusted R2 = {best['adj_r2']:.3f}")
    share, r2_interval = bootstrap(best, y, beta_cut)
    model = pd.DataFrame(dict(feature=best["features"], beta=best["enet"].coef_,
                              r=r[best["features"]].to_numpy(), bootstrap_share=share))
    model = model.sort_values("beta", key=abs, ascending=False, kind="mergesort")
    say("  beta = outcome points per 1 SD of the feature; 0.000 = shrunk to zero, still part of the model")
    for row in model.itertuples():
        say(f"  {row.feature:36s} beta = {row.beta:+.3f}")

    say(f"\nCheck: bootstrap stability (the chosen model refitted in {RESAMPLES:,} resamples)")
    say(f"  R2 across resamples, 95% interval: [{r2_interval[0]:.3f}, {r2_interval[1]:.3f}]")
    say(f"  share of resamples with |beta| > {beta_cut:g} (* = at least 80%):")
    for row in model.sort_values("bootstrap_share", ascending=False, kind="mergesort").itertuples():
        say(f"  {row.feature:36s} {row.bootstrap_share:6.1%} {'*' if row.bootstrap_share >= 0.8 else ''}")

    say("\nCheck: nested cross-validation (Steps 2-6 repeated in every training fold)")
    r2, chosen_k = nested_cv(df, features, outcome)
    say(f"  out-of-sample R2: M = {r2.mean():.3f}, SD = {r2.std():.3f} over {REPEATS} repeats")
    say(f"  k chosen in the {FOLDS * REPEATS} training folds: " + ", ".join(f"{k} ({c} folds)" for k, c in chosen_k.items()))

    grid.to_csv(out / "grid.csv", index=False)
    model.round(4).to_csv(out / "model.csv", index=False)
    say(f"\nSaved in {out}: report.txt, grid.csv, model.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help=".csv or .xlsx with the columns text_id, text and the outcome")
    source.add_argument("--features", help=".csv or .xlsx with feature columns and the outcome")
    ap.add_argument("--outcome", default="score", help="column holding the quality score (default: score)")
    ap.add_argument("--prefix", default="OST_", help="feature columns start with this (default: OST_)")
    ap.add_argument("--beta-cut", type=float, default=BETA_CUT,
                    help="bootstrap check: |beta| to exceed, in outcome points (default: 0.05, for an outcome with SD 2.1)")
    ap.add_argument("--out", help="folder for the results (default: results/<date_time>)")
    args = ap.parse_args()

    out = Path(args.out or f"results/{datetime.now():%Y-%m-%d_%H%M}")
    out.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.addHandler(logging.FileHandler(out / "report.txt", mode="w"))
    warnings.simplefilter("ignore", ConvergenceWarning)

    path = Path(args.data or args.features)
    table = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path, encoding="utf-8-sig")
    say(f"Input: {path} ({len(table)} rows)")
    if args.data:
        table = extract(table, args.outcome)
        table.to_csv(out / "features.csv", index=False)
    features = [c for c in table.columns if c.startswith(args.prefix) and c != args.outcome]
    if args.outcome not in table.columns or not features:
        sys.exit(f"Need a column named {args.outcome} and feature columns starting with {args.prefix!r} in {path}.")
    run(table, features, args.outcome, out, args.beta_cut)


if __name__ == "__main__":
    main()
