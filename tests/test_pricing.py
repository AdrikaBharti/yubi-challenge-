"""Invariants of the spread -> price conversion."""
import numpy as np
from hypothesis import given, settings, strategies as st

from src.pricing import benchmark_yield_pct, price_from_spread


@settings(max_examples=100, deadline=None)
@given(half_years=st.integers(min_value=1, max_value=60))
def test_par_bond_prices_at_par(half_years):
    """If the coupon equals the yield, the bond must be worth exactly 100."""
    tenor = half_years / 2
    y = float(benchmark_yield_pct(tenor))
    assert abs(price_from_spread(y, tenor, 0.0)[0] - 100.0) < 1e-9


@settings(max_examples=200, deadline=None)
@given(coupon=st.floats(0, 30), tenor=st.floats(0.01, 30), s=st.floats(0, 1500), delta=st.floats(1, 500))
def test_price_strictly_decreases_as_spread_rises(coupon, tenor, s, delta):
    assert price_from_spread(coupon, tenor, s)[0] > price_from_spread(coupon, tenor, s + delta)[0]


@settings(max_examples=100, deadline=None)
@given(c=st.floats(0, 25), extra=st.floats(0.1, 5), tenor=st.floats(0.5, 30), s=st.floats(0, 800))
def test_higher_coupon_means_higher_price(c, extra, tenor, s):
    assert price_from_spread(c + extra, tenor, s)[0] > price_from_spread(c, tenor, s)[0]


@settings(max_examples=100, deadline=None)
@given(coupon=st.floats(0, 30), tenor=st.floats(0.001, 40), s=st.floats(0, 3000))
def test_price_is_positive_and_finite(coupon, tenor, s):
    p = price_from_spread(coupon, tenor, s)[0]
    assert np.isfinite(p) and p > 0


def test_pricing_is_deterministic():
    a = price_from_spread([8.0, 9.5], [5.0, 7.3], [120.0, 300.0])
    b = price_from_spread([8.0, 9.5], [5.0, 7.3], [120.0, 300.0])
    assert np.array_equal(a, b)