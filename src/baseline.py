"""Step 2: the simple baseline. Every fancy model must beat this.

Idea: for each rating, take the average spread of training bonds as the guess,
and the 5th/95th percentile of their spreads as the range.
Run:  python -m src.baseline
"""
import numpy as np
import pandas as pd

from src.metrics import coverage, mae, mean_width


def split_data(df, seed=42):
    """Shuffle, then cut into 60% train / 20% calibration / 20% test.
    - train: the model learns from this
    - calibration: used later to fix the ranges (conformal step)
    - test: the final exam, never touched until the end
    """
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    a, b = int(0.6 * n), int(0.8 * n)
    return shuffled.iloc[:a], shuffled.iloc[a:b], shuffled.iloc[b:]


class RatingBucketBaseline:
    """Matrix pricing: the guess depends ONLY on the rating."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha  # 0.1 means "90% range"

    def fit(self, train):
        g = train.groupby("rating")["spread_bps"]
        self.table_ = pd.DataFrame({
            "point": g.mean(),
            "lo": g.quantile(self.alpha / 2),
            "hi": g.quantile(1 - self.alpha / 2),
        })
        return self

    def predict(self, df):
        t = self.table_.loc[df["rating"]]
        return t["point"].to_numpy(), t["lo"].to_numpy(), t["hi"].to_numpy()


if __name__ == "__main__":
    df = pd.read_csv("data/bonds.csv")
    train, calib, test = split_data(df)
    print(f"train={len(train)}  calibration={len(calib)}  test={len(test)}")

    model = RatingBucketBaseline(alpha=0.1).fit(train)
    point, lo, hi = model.predict(test)
    y = test["spread_bps"].to_numpy()

    print("\n--- Baseline results on the test set (90% ranges) ---")
    print(f"MAE (avg error of point guess): {mae(y, point):.1f} bps")
    print(f"Coverage (want ~0.90):          {coverage(y, lo, hi):.3f}")
    print(f"Mean range width:               {mean_width(lo, hi):.1f} bps")

    print("\nCoverage per rating (honesty inside each group):")
    for r in ["AAA", "AA", "A", "BBB", "BB", "B"]:
        m = (test["rating"] == r).to_numpy()
        print(f"  {r:>3}: coverage={coverage(y[m], lo[m], hi[m]):.3f}  width={mean_width(lo[m], hi[m]):.0f} bps")

    print("\nCoverage for liquid vs illiquid bonds:")
    for name, flag in [("liquid", True), ("illiquid", False)]:
        m = (test["is_liquid"] == flag).to_numpy()
        print(f"  {name:>8}: coverage={coverage(y[m], lo[m], hi[m]):.3f}")