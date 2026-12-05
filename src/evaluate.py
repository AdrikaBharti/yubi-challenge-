"""Step 5: honest, repeated evaluation + the calibration chart.
Repeats the whole experiment on many different random splits and averages,
so the results are not just luck of one split.
Run:  python -m src.evaluate
"""
import time

import matplotlib
matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baseline import split_data
from src.conformal import ConformalSpreadModel
from src.metrics import coverage, mean_width

ALPHAS = [0.05, 0.10, 0.20]   # promising 95%, 90%, 80% ranges
N_SPLITS = 10
METHODS = {"raw quantile (no calibration)": None,
           "conformal (global)": False,
           "conformal + Mondrian": True}


def run(df):
    rows = []
    for alpha in ALPHAS:
        for seed in range(N_SPLITS):
            train, calib, test = split_data(df, seed=seed)
            y = test["spread_bps"].to_numpy()
            glob = ConformalSpreadModel(alpha, mondrian=False).fit(train, calib)
            mond = ConformalSpreadModel(alpha, mondrian=True).fit(train, calib)
            _, lo, hi = glob.base.predict(test)              # raw model, before calibration
            outputs = {"raw quantile (no calibration)": (lo, hi),
                       "conformal (global)": glob.predict(test)[1:],
                       "conformal + Mondrian": mond.predict(test)[1:]}
            for name, (lo, hi) in outputs.items():
                rowd = {"alpha": alpha, "seed": seed, "method": name,
                        "coverage": coverage(y, lo, hi), "width": mean_width(lo, hi)}
                for r in ["AAA", "B"]:
                    m = (test["rating"] == r).to_numpy()
                    rowd[f"cov_{r}"] = coverage(y[m], lo[m], hi[m])
                m = (test["is_liquid"] == False).to_numpy()
                rowd["cov_illiquid"] = coverage(y[m], lo[m], hi[m])
                rows.append(rowd)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t0 = time.time()
    df = pd.read_csv("data/bonds.csv")
    res = run(df)
    summary = res.groupby(["alpha", "method"], sort=False)[
        ["coverage", "width", "cov_AAA", "cov_B", "cov_illiquid"]].mean().round(3)
    summary.to_csv("results/metrics.csv")
    print(f"Averages over {N_SPLITS} random splits:\n")
    print(summary.to_string())

    plt.figure(figsize=(5.5, 5))
    plt.plot([0.75, 1], [0.75, 1], "k--", label="perfect honesty")
    for name in METHODS:
        s = summary.xs(name, level="method")
        plt.plot(1 - s.index, s["coverage"], "o-", label=name)
    plt.xlabel("promised coverage"); plt.ylabel("actual coverage")
    plt.title("Calibration: promised vs actual"); plt.legend(fontsize=8); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig("results/calibration.png", dpi=130)
    print(f"\nSaved results/metrics.csv and results/calibration.png  ({time.time()-t0:.0f}s)")