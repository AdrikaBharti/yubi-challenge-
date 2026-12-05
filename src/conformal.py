"""Step 4: conformal calibration (CQR) - makes the ranges HONEST.
Run:  python -m src.conformal
"""
import numpy as np
import pandas as pd

from src.baseline import split_data
from src.metrics import coverage, mae, mean_width
from src.quantile_model import QuantileSpreadModel

MIN_GROUP_SIZE = 30  # a group with fewer calibration bonds is too small to trust


def conformal_correction(scores, alpha):
    """The widening amount: the (1-alpha) quantile of the scores, with the
    small 'finite-sample' adjustment (n+1) that gives the mathematical guarantee."""
    n = len(scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:           # too few points to promise anything -> be maximally cautious
        return np.inf
    return float(np.quantile(scores, level, method="higher"))


class ConformalSpreadModel:
    def __init__(self, alpha=0.1, mondrian=True, group_col="rating", seed=42):
        self.alpha, self.mondrian, self.group_col = alpha, mondrian, group_col
        self.base = QuantileSpreadModel(alpha=alpha, seed=seed)

    def fit(self, train, calib):
        self.base.fit(train)
        _, lo, hi = self.base.predict(calib)
        y = calib["spread_bps"].to_numpy()
        scores = np.maximum(lo - y, y - hi)     # how badly each calibration range missed (negative = inside)
        self.q_global_ = conformal_correction(scores, self.alpha)
        self.q_group_ = {}
        if self.mondrian:
            for g, idx in calib.groupby(self.group_col).indices.items():
                if len(idx) >= MIN_GROUP_SIZE:
                    self.q_group_[g] = conformal_correction(scores[idx], self.alpha)
        return self

    def predict(self, df):
        point, lo, hi = self.base.predict(df)
        if self.mondrian:  # unseen or tiny group -> fall back to the global correction
            q = np.array([self.q_group_.get(g, self.q_global_) for g in df[self.group_col]])
        else:
            q = np.full(len(df), self.q_global_)
        return point, lo - q, hi + q


def report(name, y, point, lo, hi, test):
    print(f"\n=== {name} ===")
    print(f"MAE {mae(y, point):.1f} | Coverage {coverage(y, lo, hi):.3f} | Width {mean_width(lo, hi):.1f} bps")
    for r in ["AAA", "AA", "A", "BBB", "BB", "B"]:
        m = (test["rating"] == r).to_numpy()
        print(f"  {r:>3}: coverage={coverage(y[m], lo[m], hi[m]):.3f}  width={mean_width(lo[m], hi[m]):.0f}")
    for nm, flag in [("liquid", True), ("illiquid", False)]:
        m = (test["is_liquid"] == flag).to_numpy()
        print(f"  {nm:>8}: coverage={coverage(y[m], lo[m], hi[m]):.3f}")


if __name__ == "__main__":
    df = pd.read_csv("data/bonds.csv")
    train, calib, test = split_data(df)
    y = test["spread_bps"].to_numpy()

    for name, mond in [("Conformal (one global correction)", False),
                       ("Conformal + Mondrian (per-rating correction)", True)]:
        m = ConformalSpreadModel(alpha=0.1, mondrian=mond).fit(train, calib)
        point, lo, hi = m.predict(test)
        report(name, y, point, lo, hi, test)
        if mond:
            print("\nCorrections (bps added to each side):", {k: round(v, 1) for k, v in m.q_group_.items()})