"""The four specialized tools pooled into one 127-index set (Section 3.5).

Runs the same protocol, nested cross-validation and mechanics-free check as Table 5, using the
functions of tool_comparison.py, c2_nested_cv.py and c1_robustness.py.

    python3 union_pool.py      (about 30 seconds)
"""
import os

import numpy as np
import pandas as pd

from tool_comparison import tool_columns, select_tool
from c2_nested_cv import nested_cv
from c1_robustness import protocol

np.random.seed(42)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "c1_robustness_dataset.csv")
TARGET = "Writing_Quality_Sum_Score"
SPECIALIZED = ["T.E.R.A.", "Coh-Metrix", "L2SCA", "LCA"]


def main():
    df = pd.read_csv(DATA)
    df["crit_mechfree"] = df[["Content_Reversed", "Structure_Reversed", "Vocabulary_Reversed"]].sum(axis=1)
    tools = tool_columns(df)
    union = [f for t in SPECIALIZED for f in tools[t]]

    fit = select_tool(df, union, df[TARGET])
    nest = nested_cv(df, union, "Union")
    mf_p, mf_adj, _ = protocol(df, union, "crit_mechfree")
    by_tool = {t: sum(f in tools[t] for f in fit["feats"]) for t in SPECIALIZED}

    print(f"\nPooled specialized tools (n = {fit['n']}): "
          + " + ".join(f"{t} {len(tools[t])}" for t in SPECIALIZED) + f" = {len(union)} indices")
    print(f"  features entering      {fit['p']}/{fit['total']} (top-{fit['k']}, max VIF {fit['max_vif']:.1f})")
    print("  by tool                " + ", ".join(f"{t} {c}" for t, c in by_tool.items()))
    print(f"  R2                     {fit['r2']:.3f}")
    print(f"  adjusted R2            {fit['adj']:.3f}")
    print(f"  nested R2 (M +/- SD)   {nest['nested_r2_mean']:.3f} +/- {nest['nested_r2_sd']:.3f}")
    print(f"  mechanics-free adj R2  {mf_adj:.3f} ({mf_p} entering)")
    print("  selected: " + ", ".join(fit["feats"]))


if __name__ == "__main__":
    main()
