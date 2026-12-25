"""Group models for native and non-native writers (Table 6, Figure 3).

The bootstraps draw from one seed-42 stream in the order of the reported run (full model, then
native, then non-native), and each starts with a refit on all rows, so the stability column and
the R2 intervals reproduce exactly. Saves Table 6 as CSV and Figure 3 as PNG and PDF.

    python3 group_analysis.py
"""

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Patch

from feature_selection import calculate_vif, iterative_vif_removal

warnings.filterwarnings("ignore")
np.random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "data",
                         "Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv")
FIG_DIR = os.path.join(HERE, "..", "docs", "figures")
TARGET = "Writing_Quality_Sum_Score"
GRID = [5, 10, 15, 20, 25]
BOOT_THRESH, N_BOOT = 0.05, 1000

ENCV = dict(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], alphas=np.logspace(-3, 1, 30),
            cv=10, max_iter=5000, random_state=42)

rcParams["pdf.fonttype"] = 42
rcParams["font.family"] = "serif"


def select_group(gdf, pool, gy):
    """Run the protocol within one group; return the selected configuration."""
    ranked = sorted(pool, key=lambda f: abs(gdf[f].corr(gy)), reverse=True)
    cands = []
    for k in sorted(set(min(k, len(pool)) for k in GRID)):
        feats_k, _ = iterative_vif_removal(gdf, ranked[:k].copy(), threshold=10)
        if len(feats_k) < 2:
            continue
        X = StandardScaler().fit_transform(gdf[feats_k])
        m = ElasticNetCV(**ENCV).fit(X, gy.values)
        r2 = r2_score(gy, m.predict(X))
        p = len(feats_k)
        adj = 1 - (1 - r2) * (len(gy) - 1) / (len(gy) - p - 1)
        cands.append(dict(k=k, feats=feats_k, coef=m.coef_.copy(), r2=r2, adj=adj,
                          p=p, n=len(gy), max_vif=float(calculate_vif(gdf[feats_k])["VIF"].max()),
                          alpha=float(m.alpha_), l1=float(m.l1_ratio_), Xs=X, y=gy.values))
    valid = [c for c in cands if c["max_vif"] < 10]
    valid.sort(key=lambda c: (-c["adj"], c["p"]))
    return valid[0]


def bootstrap(Xs, y, feats, alpha, l1):
    """Bootstrap selection stability + apparent-R^2 95% CI (1,000 resamples)."""
    n = len(y)
    ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=5000).fit(Xs, y)  # keeps the stream aligned
    boot_r2, sel = [], {f: 0 for f in feats}
    for _ in range(N_BOOT):
        idx = np.random.choice(n, n, replace=True)
        mb = ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=5000).fit(Xs[idx], y[idx])
        boot_r2.append(r2_score(y[idx], mb.predict(Xs[idx])))
        for j, f in enumerate(feats):
            if abs(mb.coef_[j]) > BOOT_THRESH:
                sel[f] += 1
    boot_r2 = np.array(boot_r2)
    return dict(ci=[float(np.percentile(boot_r2, 2.5)), float(np.percentile(boot_r2, 97.5))],
                stability={f: sel[f] / N_BOOT for f in feats})


LABELS = {
    "OST_vocabulary_sophistication": "WordNet Senses per Content Word",
    "OST_context_sensitive_count": "WordNet Form–Lemma Mismatches",
}


def title_case(name):
    return LABELS.get(name, default_label(name))


def default_label(name):
    return name.replace("OST_", "").replace("_", " ").title()


def main():
    df = pd.read_csv(DATA_PATH)
    y = df[TARGET]
    ost = [c for c in df.columns if c.startswith("OST_")]

    # The reported run bootstrapped the full model before the groups.
    full = select_group(df, ost, y)
    full_ci = bootstrap(full["Xs"], full["y"], full["feats"], full["alpha"], full["l1"])["ci"]

    groups = {}
    print("=" * 70)
    print("GROUP MODELS (cv=10, grid {5,10,15,20,25}) -- Table 6")
    print("=" * 70)
    print(f"Full model bootstrap, drawn first: R2 95% CI = [{full_ci[0]:.3f}, {full_ci[1]:.3f}]")
    for name, code in [("Native (L1)", 0), ("Non-native (L2)", 1)]:
        gdf = df[df["Primary_Language"] == code].copy()
        gy = gdf[TARGET]
        win = select_group(gdf, ost, gy)
        win.update(bootstrap(win["Xs"], win["y"], win["feats"], win["alpha"], win["l1"]))
        groups[name] = win
        print(f"\n{name}  n={win['n']}  top-{win['k']} -> VIF<10 -> {win['p']} features")
        print(f"  R2 = {win['r2']:.3f}  Adj R2 = {win['adj']:.3f}  "
              f"max VIF = {win['max_vif']:.2f}  alpha = {win['alpha']:.3f}  l1 = {win['l1']:.2f}")
        print(f"  Bootstrap R2 95% CI = [{win['ci'][0]:.3f}, {win['ci'][1]:.3f}]")
        order = np.argsort(-np.abs(win["coef"]))
        for j in order:
            f = win["feats"][j]
            print(f"    {title_case(f):32s} beta = {win['coef'][j]:+.3f}  "
                  f"stability = {win['stability'][f]*100:5.1f}%")

    # Table 6 as CSV
    rows = []
    for name in ["Native (L1)", "Non-native (L2)"]:
        g = groups[name]
        for j in np.argsort(-np.abs(g["coef"])):
            f = g["feats"][j]
            rows.append({"Group": name, "n": g["n"], "Feature": title_case(f),
                         "Std_ElasticNet_Beta": round(float(g["coef"][j]), 3),
                         "Bootstrap_Stability_pct": round(g["stability"][f] * 100, 1),
                         "R2": round(g["r2"], 3), "Adj_R2": round(g["adj"], 3),
                         "Boot_R2_CI": f"[{round(g['ci'][0], 3)}, {round(g['ci'][1], 3)}]"})
    csv_path = os.path.join(HERE, "table6_group_models.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # Figure 3
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.48, 2.9))
    panels = [("Native (L1)", "Native speakers"), ("Non-native (L2)", "Non-native speakers")]
    panel_features = []
    for ax, (key, disp) in zip(axes, panels):
        g = groups[key]
        order = np.argsort(np.abs(g["coef"]))              # ascending |beta|
        feats = [g["feats"][i] for i in order]
        betas = [g["coef"][i] for i in order]
        for yi, b in enumerate(betas):
            if b >= 0:
                ax.barh(yi, b, color="#333333", edgecolor="black", height=0.62)
            else:
                ax.barh(yi, b, facecolor="white", edgecolor="black", hatch="////", height=0.62)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(feats)))
        panel_features.append(feats)
        ax.set_yticklabels([default_label(f) for f in feats], fontsize=8)
        ax.set_xlabel("Standardized coefficient", fontsize=8)
        ax.set_title(f"{disp} (n = {g['n']}, {g['p']} features)\n"
                     f"R² = {g['r2']:.3f}, Adj. R² = {g['adj']:.3f}", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    leg = [Patch(facecolor="#333333", edgecolor="black", label="Positive association"),
           Patch(facecolor="white", edgecolor="black", hatch="////", label="Negative association")]
    fig.legend(handles=leg, loc="lower center", ncol=2, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    # Wrap the longer labels only in the figure, after sizing the panels.
    for ax, names in zip(axes, panel_features):
        labels = [title_case(f).replace("Senses per", "Senses\nper")
                  .replace("Lemma Mismatches", "Lemma\nMismatches") for f in names]
        for tick in ax.set_yticklabels(labels):
            if "\n" in tick.get_text():
                tick.set_linespacing(1.15)
    png = os.path.join(FIG_DIR, "figure3_group_coefficients_bw.png")
    pdf = os.path.join(FIG_DIR, "figure3_group_coefficients_bw.pdf")
    plt.savefig(png, dpi=500, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {png}")
    print(f"Saved: {pdf}")


if __name__ == "__main__":
    main()
