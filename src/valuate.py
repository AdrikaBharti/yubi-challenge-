"""Step 7: the user-facing command. Value ANY list of bonds, safely.

Run the demo:   python -m src.valuate
Run your data:  python -m src.valuate --input my_bonds.csv --output results/valuations.csv --alpha 0.1

Input needs columns: rating, tenor_years, coupon_pct
Optional columns:    sector, issue_size_cr, days_since_trade, is_liquid  (missing is OK)
"""
import argparse
import os

import numpy as np
import pandas as pd

from src.baseline import split_data
from src.conformal import ConformalSpreadModel
from src.data_gen import RATINGS, generate_bonds
from src.pricing import spread_range_to_price_range

RATING_NUM = {r: i for i, r in enumerate(RATINGS)}
OPTIONAL = ["sector", "issue_size_cr", "days_since_trade", "is_liquid"]
UNCERTAIN_WIDEN = 0.25   # low-confidence bonds: extend each side by 25% of the range width
ABSTAIN_TENOR_FACTOR = 1.5  # tenor above 1.5x the longest training tenor -> refuse to price


class Valuator:
    def __init__(self, alpha=0.1, seed=42):
        self.alpha, self.seed = alpha, seed

    def fit(self, bonds):
        train, calib, _ = split_data(bonds, seed=self.seed)
        n = len(bonds)                                   # use 75% to train, 25% to calibrate
        a = int(0.75 * n)
        shuffled = bonds.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        train, calib = shuffled.iloc[:a], shuffled.iloc[a:]
        self.model_ = ConformalSpreadModel(self.alpha, mondrian=True, seed=self.seed).fit(train, calib)
        self.tenor_range_ = (bonds["tenor_years"].min(), bonds["tenor_years"].max())
        return self

    @staticmethod
    def _prepare(df):
        d = df.copy()
        for c in OPTIONAL:
            if c not in d.columns:
                d[c] = np.nan
        d["rating"] = d["rating"].astype(str).str.strip().str.upper()
        d["rating_num"] = d["rating"].map(RATING_NUM).astype(float)   # unknown rating -> NaN
        # every numeric column: text/garbage -> NaN, +-infinity -> NaN
        for c in ["tenor_years", "coupon_pct", "issue_size_cr", "days_since_trade", "is_liquid"]:
            d[c] = pd.to_numeric(d[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        return d

    def value(self, df):
        d = self._prepare(df)
        n = len(d)
        point, lo, hi = self.model_.predict(d)

        rn = d["rating_num"].to_numpy()
        ten = d["tenor_years"].to_numpy()
        missing = d[["sector", "issue_size_cr", "is_liquid"]].isna().any(axis=1).to_numpy()
        t_min, t_max = self.tenor_range_

        reasons = [[] for _ in range(n)]
        abstain = np.zeros(n, dtype=bool)     # refuse to price (model cannot extrapolate)
        uncertain = np.zeros(n, dtype=bool)   # price it, but widen the range and flag LOW
        for i in range(n):
            if np.isnan(rn[i]):
                abstain[i] = True
                reasons[i].append("unknown rating (cannot extrapolate)")
            if np.isfinite(ten[i]) and ten[i] > t_max * ABSTAIN_TENOR_FACTOR:
                abstain[i] = True
                reasons[i].append("tenor far above training range (cannot extrapolate)")
            elif np.isfinite(ten[i]) and not (t_min <= ten[i] <= t_max):
                uncertain[i] = True
                reasons[i].append("tenor outside training range")
            if missing[i]:
                uncertain[i] = True
                reasons[i].append("missing data")

        # low-confidence bonds get a WIDER range (never narrower)
        ext = UNCERTAIN_WIDEN * (hi - lo) * uncertain
        lo, hi = lo - ext, hi + ext

        # price only bonds that are valid AND not abstained
        valid = (np.isfinite(ten) & (ten > 0)
                 & d["coupon_pct"].notna().to_numpy() & (d["coupon_pct"].to_numpy() >= 0)
                 & (d["coupon_pct"].to_numpy() <= 100))
        priced = valid & ~abstain
        p = np.full((3, n), np.nan)
        if priced.any():
            p[:, priced] = spread_range_to_price_range(d[priced], lo[priced], hi[priced], point[priced])

        spreads = np.vstack([point, lo, hi]).round(1)
        spreads[:, abstain] = np.nan   # a spread guess we refuse to stand behind is not shown

        confidence = np.where(uncertain, "LOW", "OK").astype(object)
        confidence[abstain] = "ABSTAIN"
        reason = np.array(["; ".join(r) for r in reasons], dtype=object)
        confidence[~valid] = "UNPRICEABLE"
        reason[~valid] = "invalid tenor or coupon"

        return pd.DataFrame({
            "bond_id": d["bond_id"] if "bond_id" in d else np.arange(n),
            "spread_bps": spreads[0], "spread_lo": spreads[1], "spread_hi": spreads[2],
            "price": p[0].round(2), "price_lo": p[1].round(2), "price_hi": p[2].round(2),
            "confidence": confidence, "reason": reason,
        })


def make_demo_input():
    """Fresh bonds the model never saw, plus nasty edge cases."""
    base = generate_bonds(n=40, seed=7).drop(columns=["spread_bps"]).head(6)
    nasty = pd.DataFrame([
        dict(bond_id="EDGE-unknown-rating", rating="CCC", tenor_years=5, coupon_pct=12.0, sector="tech"),
        dict(bond_id="EDGE-missing-fields", rating="BBB", tenor_years=6, coupon_pct=9.0),
        dict(bond_id="EDGE-1-day", rating="A", tenor_years=1 / 365, coupon_pct=8.0, sector="bank", issue_size_cr=300, is_liquid=True),
        dict(bond_id="EDGE-50-years", rating="AA", tenor_years=50, coupon_pct=8.0, sector="infra", issue_size_cr=300, is_liquid=False),
        dict(bond_id="EDGE-no-tenor", rating="A", tenor_years=np.nan, coupon_pct=8.0),
        dict(bond_id="EDGE-messy-rating", rating=" bb ", tenor_years=4, coupon_pct=10.0, sector="energy", issue_size_cr=120, is_liquid=False),
    ])
    return pd.concat([base, nasty], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description="Value illiquid bonds with honest price ranges.")
    ap.add_argument("--train", default="data/bonds.csv", help="bonds with known spreads")
    ap.add_argument("--input", default=None, help="bonds to value (default: built-in demo)")
    ap.add_argument("--output", default="results/valuations.csv")
    ap.add_argument("--alpha", type=float, default=0.1, help="0.1 = 90%% range")
    a = ap.parse_args()

    if not os.path.exists(a.train):
        os.makedirs(os.path.dirname(a.train) or ".", exist_ok=True)
        generate_bonds().to_csv(a.train, index=False)
    if a.input and not os.path.exists(a.input):
        ap.error(f"input file '{a.input}' not found. Check the path (current folder: {os.getcwd()})")
    train = pd.read_csv(a.train)
    todo = pd.read_csv(a.input) if a.input else make_demo_input()

    out = Valuator(alpha=a.alpha).fit(train).value(todo)
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    out.to_csv(a.output, index=False)

    show = out[["bond_id", "price", "price_lo", "price_hi", "confidence", "reason"]]
    print(show.to_string(index=False))
    print(f"\nWrote {len(out)} valuations to {a.output}  ({int((1 - a.alpha) * 100)}% ranges)")


if __name__ == "__main__":
    main()