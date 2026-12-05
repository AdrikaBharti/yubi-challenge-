"""Step 3: a LightGBM model that predicts a LOW, MIDDLE and HIGH spread.
Run:  python -m src.quantile_model
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.baseline import split_data
from src.features import build_features
from src.metrics import coverage, mae, mean_width


class QuantileSpreadModel:
    def __init__(self, alpha=0.1, seed=42):
        self.alpha = alpha
        self.seed = seed

    def _make(self, q):
        return lgb.LGBMRegressor(
            objective="quantile", alpha=q,        # q=0.05 -> "5% of true values fall below my guess"
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            min_child_samples=20, random_state=self.seed,
            deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1,
        )

    def fit(self, train):
        X, y = build_features(train), train["spread_bps"]
        self.models_ = {q: self._make(q).fit(X, y)
                        for q in (self.alpha / 2, 0.5, 1 - self.alpha / 2)}
        return self

    def predict(self, df):
        X = build_features(df)
        qs = sorted(self.models_)
        raw = np.column_stack([self.models_[q].predict(X) for q in qs])
        lo, point, hi = np.sort(raw, axis=1).T    # sorting guarantees lo <= point <= hi
        return point, lo, hi


if __name__ == "__main__":
    df = pd.read_csv("data/bonds.csv")
    train, calib, test = split_data(df)
    model = QuantileSpreadModel(alpha=0.1).fit(train)
    point, lo, hi = model.predict(test)
    y = test["spread_bps"].to_numpy()

    print("--- Quantile model on the test set (90% ranges, NOT yet calibrated) ---")
    print(f"MAE:      {mae(y, point):.1f} bps   (baseline: 42.7)")
    print(f"Coverage: {coverage(y, lo, hi):.3f}      (want ~0.90)")
    print(f"Width:    {mean_width(lo, hi):.1f} bps   (baseline: 182.3)")

    print("\nCoverage per rating:")
    for r in ["AAA", "AA", "A", "BBB", "BB", "B"]:
        m = (test["rating"] == r).to_numpy()
        print(f"  {r:>3}: coverage={coverage(y[m], lo[m], hi[m]):.3f}  width={mean_width(lo[m], hi[m]):.0f} bps")
    print("\nLiquid vs illiquid:")
    for name, flag in [("liquid", True), ("illiquid", False)]:
        m = (test["is_liquid"] == flag).to_numpy()
        print(f"  {name:>8}: coverage={coverage(y[m], lo[m], hi[m]):.3f}  width={mean_width(lo[m], hi[m]):.0f} bps")