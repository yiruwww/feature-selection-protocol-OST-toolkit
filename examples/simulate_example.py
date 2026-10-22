"""An example with made-up data: what the output looks like when there is something to find.

Simulates 100 texts with 20 features and a score from 0 to 33. Four features drive the
score (true R2 = .50) and sixteen do not. Runs the protocol on that table and prints the
planted effects next to the recovered ones. Nothing printed here is a result.

    python examples/simulate_example.py [output folder]
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/example_simulated")
out.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
n = 100
names = [f"feature_{i:02d}" for i in range(1, 21)]
X = pd.DataFrame(rng.normal(size=(n, 20)), columns=names)
X["feature_20"] = X["feature_19"] + 0.2 * rng.normal(size=n)     # nearly a copy of feature_19, for Step 4

planted = pd.Series({"feature_01": -0.9, "feature_02": 0.5, "feature_03": 0.5, "feature_04": -0.4})
Z = (X - X.mean()) / X.std(ddof=0)
signal = Z[planted.index] @ planted
latent = signal + rng.normal(0, signal.std(ddof=0), n)          # equal parts signal and noise: R2 = .50
score = np.clip(np.round(25.5 + 6.2 * (latent - latent.mean()) / latent.std(ddof=0)), 0, 33)
planted *= 6.2 / latent.std(ddof=0)                             # in score points per 1 SD, like the betas

X.assign(score=score.astype(int)).to_csv(out / "simulated_table.csv", index=False)
print("SIMULATED DATA: an illustration, not a result.\n", flush=True)
protocol = Path(__file__).resolve().parents[1] / "analysis" / "protocol.py"
subprocess.run([sys.executable, protocol, "--features", out / "simulated_table.csv",
                "--prefix", "feature_", "--beta-cut", "0.15", "--out", out], check=True)

model = pd.read_csv(out / "model.csv").set_index("feature")
compare = pd.DataFrame({"planted": planted.round(2), "recovered": model["beta"].round(2),
                        "bootstrap_share": model["bootstrap_share"]}).reindex(planted.index.union(model.index))
print("\nPlanted and recovered (blank = not planted, or not in the chosen model):")
print(compare.sort_values("planted", key=abs, ascending=False).fillna("").to_string())
