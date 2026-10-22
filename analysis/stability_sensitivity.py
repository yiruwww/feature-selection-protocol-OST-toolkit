"""Stable-feature counts under other cutoffs, sign consistency and percentile intervals (Section 3.4).

Counts the stable features of the 13-feature model at coefficient cutoffs .025, .05, .10 and
frequency thresholds 70, 80, 90%, and prints each coefficient's sign shares and interval for the
full and group models. The random stream follows the reported run, as in group_analysis.py.

    python3 stability_sensitivity.py
"""

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.metrics import r2_score

from protocol import select

warnings.simplefilter("ignore", ConvergenceWarning)
np.random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "data",
                         "Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv")
TARGET = "Writing_Quality_Sum_Score"
N_BOOT = 1000
CUTS = (0.025, 0.05, 0.10)
FREQS = (70, 80, 90)


def bootstrap_coefs(X, y, alpha, l1):
    """Coefficients and R2 of the model refitted in 1,000 resamples."""
    # The reported run fitted the full sample first; every ElasticNet fit takes one
    # draw from the global generator, so this fit keeps the resamples identical.
    ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=5000).fit(X, y)
    n = len(y)
    coefs, r2 = np.empty((N_BOOT, X.shape[1])), np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = np.random.choice(n, n, replace=True)
        m = ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=5000).fit(X[idx], y[idx])
        coefs[b] = m.coef_
        r2[b] = r2_score(y[idx], m.predict(X[idx]))
    return coefs, r2


def report(name, fit, coefs):
    feats, beta = fit["features"], fit["enet"].coef_
    print(f"\n{name} model: n = {fit['X'].shape[0]}, {len(feats)} features, adjusted R2 = {fit['adj_r2']:.3f}")
    print("  % of refits with |beta| above each cutoff; % with the full-sample sign, of all refits"
          " and of refits with a non-zero coefficient; % positive / negative / zero; coefficient percentiles")
    print(f"  {'feature':<30}{'beta':>7}{'>.025':>7}{'>.05':>7}{'>.10':>7}{'same sign':>11}{'of non-0':>10}"
          f"{'pos':>7}{'neg':>7}{'zero':>6}{'2.5th':>8}{'median':>8}{'97.5th':>8}")
    for j in np.argsort(-np.abs(beta)):
        c, b0 = coefs[:, j], beta[j]
        freq = [np.mean(np.abs(c) > cut) * 100 for cut in CUTS]
        pos, neg, zero = np.mean(c > 0) * 100, np.mean(c < 0) * 100, np.mean(c == 0) * 100
        nonzero = np.abs(c) > 1e-10
        if abs(b0) < 1e-10:
            same = same_nz = "-"
        else:
            same = f"{(pos if b0 > 0 else neg):.1f}"
            same_nz = f"{np.mean(np.sign(c[nonzero]) == np.sign(b0)) * 100:.1f}"
        p_lo, med, p_hi = np.percentile(c, [2.5, 50, 97.5])
        print(f"  {feats[j].replace('OST_', ''):<30}{b0:>+7.3f}" + "".join(f"{f:>7.1f}" for f in freq)
              + f"{same:>11}{same_nz:>10}{pos:>7.1f}{neg:>7.1f}{zero:>6.1f}{p_lo:>+8.3f}{med:>+8.3f}{p_hi:>+8.3f}")

    print(f"  features meeting cutoff and frequency threshold (of {len(feats)}):")
    print(f"  {'':<15}" + "".join(f"{'>= ' + str(q) + '%':>9}" for q in FREQS))
    for cut in CUTS:
        counts = (np.abs(coefs) > cut).sum(axis=0)
        print(f"  {'|beta| > ' + f'{cut:.3f}'[1:]:<15}"
              + "".join(f"{int((counts >= q * N_BOOT // 100).sum()):>9}" for q in FREQS))


def main():
    df = pd.read_csv(DATA_PATH)
    ost = [c for c in df.columns if c.startswith("OST_")]
    samples = [("Full", df),
               ("Native", df[df["Primary_Language"] == 0]),
               ("Non-native", df[df["Primary_Language"] == 1])]

    results = []
    for name, d in samples:
        _, _, fit = select(d, ost, TARGET)
        coefs, r2 = bootstrap_coefs(fit["X"], d[TARGET].to_numpy(float),
                                    fit["enet"].alpha_, fit["enet"].l1_ratio_)
        results.append((name, fit, coefs, r2))

    print("Reported values (|beta| > 0.05, 80%):")
    for name, fit, coefs, r2 in results:
        freq = (np.abs(coefs) > 0.05).mean(axis=0) * 100
        lo, hi = np.percentile(r2, [2.5, 97.5])
        print(f"  {name}: {int((freq >= 80).sum())} of {len(freq)} features >= 80%, "
              f"R2 95% interval [{lo:.3f}, {hi:.3f}]")
        for j in np.argsort(-np.abs(fit["enet"].coef_)):
            print(f"    {fit['features'][j].replace('OST_', ''):<30} beta = {fit['enet'].coef_[j]:+.3f}"
                  f"  stability = {freq[j]:5.1f}%")

    for name, fit, coefs, _ in results:
        report(name, fit, coefs)


if __name__ == "__main__":
    main()
