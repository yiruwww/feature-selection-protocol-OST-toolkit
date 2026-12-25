"""Figure 2: coefficients and bootstrap selection frequency of the full 13-feature model.

Refits the model with the functions of feature_selection.py and runs the 1,000-resample bootstrap.

    python3 make_figure2.py
"""

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV, ElasticNet
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Patch

from feature_selection import iterative_vif_removal

warnings.filterwarnings("ignore")
np.random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "data",
                         "Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv")
FIG_DIR = os.path.join(HERE, "..", "docs", "figures")
TARGET = "Writing_Quality_Sum_Score"
BOOT_THRESH, N_BOOT = 0.05, 1000

rcParams["pdf.fonttype"] = 42
rcParams["font.family"] = "serif"

tc = lambda s: s.replace("OST_", "").replace("_", " ").title()


def main():
    df = pd.read_csv(DATA_PATH)
    y = df[TARGET]
    ost = [c for c in df.columns if c.startswith("OST_")]

    # Full model: top-15 by |r| -> iterative VIF < 10 (13 features enter)
    ranked = sorted(ost, key=lambda f: abs(df[f].corr(y)), reverse=True)
    feats, _ = iterative_vif_removal(df, ranked[:15].copy(), threshold=10)
    Xs = StandardScaler().fit_transform(df[feats])
    model = ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
                         alphas=np.logspace(-3, 1, 30),
                         cv=10, max_iter=5000, random_state=42).fit(Xs, y)
    betas = list(model.coef_)

    # Bootstrap selection stability (|beta| > 0.05)
    n = len(y)
    sel = {f: 0 for f in feats}
    for _ in range(N_BOOT):
        idx = np.random.choice(n, n, replace=True)
        mb = ElasticNet(alpha=model.alpha_, l1_ratio=model.l1_ratio_,
                        max_iter=5000).fit(Xs[idx], y.iloc[idx])
        for j, f in enumerate(feats):
            if abs(mb.coef_[j]) > BOOT_THRESH:
                sel[f] += 1
    stab = [sel[f] / N_BOOT * 100 for f in feats]

    # order by |beta| ascending (coefficient panel) and by stability ascending
    order = np.argsort(np.abs(betas))
    feats_b = [feats[i] for i in order]; betas_b = [betas[i] for i in order]
    order_s = np.argsort(stab)
    feats_s = [feats[i] for i in order_s]; stab_s = [stab[i] for i in order_s]

    fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.6))

    ax1 = axes[0]
    for yi, b in enumerate(betas_b):
        if b >= 0:
            ax1.barh(yi, b, color="#333333", edgecolor="black", height=0.66)
        else:
            ax1.barh(yi, b, facecolor="white", edgecolor="black", hatch="////", height=0.66)
    ax1.axvline(0, color="black", lw=0.8)
    ax1.set_yticks(range(len(feats_b)))
    ax1.set_yticklabels([tc(f) for f in feats_b], fontsize=7.5)
    ax1.set_xlabel("Standardized coefficient", fontsize=8)
    ax1.set_title("A. Feature coefficients", fontsize=9, loc="left")
    ax1.tick_params(labelsize=7.5)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    ax2 = axes[1]
    ax2.barh(range(len(feats_s)), stab_s, color="#888888", edgecolor="black", height=0.66)
    ax2.axvline(80, color="black", lw=1.0, ls="--")
    ax2.set_yticks(range(len(feats_s)))
    ax2.set_yticklabels([tc(f) for f in feats_s], fontsize=7.5)
    ax2.set_xlabel("Bootstrap selection frequency (%)", fontsize=8)
    ax2.set_xlim(0, 105)
    ax2.set_title("B. Selection stability (1,000 resamples)", fontsize=9, loc="left")
    ax2.tick_params(labelsize=7.5)
    ax2.text(80, len(feats_s) - 0.3, " 80% threshold", fontsize=7, va="center")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    leg = [Patch(facecolor="#333333", edgecolor="black", label="Positive association"),
           Patch(facecolor="white", edgecolor="black", hatch="////", label="Negative association")]
    fig.legend(handles=leg, loc="lower center", ncol=2, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.28, -0.02))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    # Apply the longer labels after layout to preserve the panel dimensions.
    labels = {
        "OST_vocabulary_sophistication": "WordNet Senses\nper Content Word",
        "OST_context_sensitive_count": "WordNet Form–Lemma\nMismatches",
    }
    for ax, names in zip(axes, (feats_b, feats_s)):
        for tick in ax.set_yticklabels([labels.get(f, tc(f)) for f in names]):
            if "\n" in tick.get_text():
                tick.set_linespacing(1.0)

    os.makedirs(FIG_DIR, exist_ok=True)
    png = os.path.join(FIG_DIR, "figure2_full_model_bw.png")
    pdf = os.path.join(FIG_DIR, "figure2_full_model_bw.pdf")
    plt.savefig(png, dpi=500, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    n_stable = sum(1 for s in stab if s >= 80)
    print(f"Full model: {len(feats)} features; {n_stable} features >= 80% stable")
    print(f"Saved: {png}")
    print(f"Saved: {pdf}")


if __name__ == "__main__":
    main()
