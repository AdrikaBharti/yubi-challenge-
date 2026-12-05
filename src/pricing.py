"""Step 6: convert a spread (in bps) into a bond PRICE (per 100 face value).
Run:  python -m src.pricing
"""
import math

import numpy as np
import pandas as pd

from src.baseline import split_data
from src.conformal import ConformalSpreadModel
from src.metrics import coverage, mae, mean_width


def benchmark_yield_pct(tenor_years):
    """Safe 'government' yield (in %) for a given maturity - a smooth Nelson-Siegel
    curve with fixed, made-up parameters (short rates ~5.8%, long rates ~7.3%)."""
    t = np.maximum(np.asarray(tenor_years, dtype=float), 0.05)
    lam = 2.5
    f = (1 - np.exp(-t / lam)) / (t / lam)
    return 7.4 - 1.6 * f - 0.3 * (f - np.exp(-t / lam))


def price_from_spread(coupon_pct, tenor_years, spread_bps, freq=2):
    """Price = sum of (each future payment / (1 + y/freq)^(freq * time)),
    where y = benchmark yield + spread. Face value = 100.

    Simplifications (stated honestly): payment dates are counted backwards from
    maturity in equal steps of 1/freq year, and accrued interest is ignored.
    Full day-count / calendar handling is Problem 1's job, not ours.
    """
    coupon_pct = np.atleast_1d(np.asarray(coupon_pct, dtype=float))
    tenor = np.atleast_1d(np.asarray(tenor_years, dtype=float))
    spread = np.atleast_1d(np.asarray(spread_bps, dtype=float))
    y = benchmark_yield_pct(tenor) / 100 + spread / 10_000

    out = np.empty(len(tenor))
    for i in range(len(tenor)):
        n = max(1, math.ceil(tenor[i] * freq - 1e-9))        # number of payments left
        times = tenor[i] - np.arange(n)[::-1] / freq          # payment times, last one = maturity
        cash = np.full(n, coupon_pct[i] / freq)
        cash[-1] += 100.0                                     # principal comes back at maturity
        out[i] = np.sum(cash / (1 + y[i] / freq) ** (freq * times))
    return out


def spread_range_to_price_range(df, lo_spread, hi_spread, point_spread):
    """HIGHER spread => LOWER price, so the ends flip."""
    p_point = price_from_spread(df["coupon_pct"], df["tenor_years"], point_spread)
    p_lo = price_from_spread(df["coupon_pct"], df["tenor_years"], hi_spread)   # high spread -> low price
    p_hi = price_from_spread(df["coupon_pct"], df["tenor_years"], lo_spread)   # low spread -> high price
    return p_point, p_lo, p_hi


if __name__ == "__main__":
    # sanity check: if coupon == yield, a bond must price at par (100)
    y0 = float(benchmark_yield_pct(5.0))
    print(f"Sanity: coupon == yield ({y0:.4f}%), 5y bond -> price {price_from_spread(y0, 5.0, 0.0)[0]:.4f} (should be 100)")

    df = pd.read_csv("data/bonds.csv")
    train, calib, test = split_data(df)
    model = ConformalSpreadModel(alpha=0.1, mondrian=True).fit(train, calib)
    point, lo, hi = model.predict(test)
    p_point, p_lo, p_hi = spread_range_to_price_range(test, lo, hi, point)
    p_true = price_from_spread(test["coupon_pct"], test["tenor_years"], test["spread_bps"])

    out = test[["bond_id", "rating", "tenor_years", "coupon_pct", "is_liquid"]].copy()
    out["price"], out["price_lo"], out["price_hi"] = p_point.round(2), p_lo.round(2), p_hi.round(2)
    print("\nSample valuations (price per 100, 90% range):")
    print(out.head(6).to_string(index=False))

    print("\n--- Price-space results on the test set ---")
    print(f"Price MAE:        {mae(p_true, p_point):.3f} points")
    print(f"Price coverage:   {coverage(p_true, p_lo, p_hi):.3f}")
    print(f"Spread coverage:  {coverage(test['spread_bps'].to_numpy(), lo, hi):.3f}   (must be identical)")
    print(f"Mean price width: {mean_width(p_lo, p_hi):.2f} points")
    print(f"Ordered p_lo <= price <= p_hi for every bond: {bool(np.all((p_lo <= p_point) & (p_point <= p_hi)))}")