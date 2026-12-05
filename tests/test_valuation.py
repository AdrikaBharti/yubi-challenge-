"""Invariants of the full valuation pipeline: honesty, ordering, determinism, robustness."""
from functools import lru_cache

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings, strategies as st

from src.conformal import conformal_correction
from src.data_gen import generate_bonds
from src.metrics import coverage
from src.pricing import price_from_spread, spread_range_to_price_range
from src.valuate import Valuator, make_demo_input

ALLOWED = {"OK", "LOW", "ABSTAIN", "UNPRICEABLE"}


@lru_cache(maxsize=1)
def fitted():
    return Valuator(alpha=0.1, seed=42).fit(generate_bonds(n=4000, seed=1))


@lru_cache(maxsize=1)
def fresh_test_bonds():
    return generate_bonds(n=3000, seed=2)   # a market the model never saw


# ---------- honesty ----------
def test_coverage_is_close_to_promise_on_fresh_data():
    test = fresh_test_bonds()
    _, lo, hi = fitted().model_.predict(test)
    cov = coverage(test["spread_bps"].to_numpy(), lo, hi)
    assert 0.86 <= cov <= 0.96, f"coverage {cov:.3f} is not near the promised 0.90"


def test_price_coverage_matches_spread_coverage():
    """Price falls as spread rises, so the conformal guarantee carries over to prices."""
    test = fresh_test_bonds()
    point, lo, hi = fitted().model_.predict(test)
    p_point, p_lo, p_hi = spread_range_to_price_range(test, lo, hi, point)
    p_true = price_from_spread(test["coupon_pct"], test["tenor_years"], test["spread_bps"])
    spread_cov = coverage(test["spread_bps"].to_numpy(), lo, hi)
    price_cov = coverage(p_true, p_lo, p_hi)
    assert price_cov >= spread_cov and price_cov - spread_cov < 0.002


def test_ranges_are_ordered():
    out = fitted().value(fresh_test_bonds())
    assert (out["spread_lo"] <= out["spread_bps"]).all() and (out["spread_bps"] <= out["spread_hi"]).all()
    assert (out["price_lo"] <= out["price"]).all() and (out["price"] <= out["price_hi"]).all()


def test_small_calibration_group_refuses_to_promise():
    assert conformal_correction(np.array([1.0, 2.0, 3.0]), alpha=0.1) == np.inf


# ---------- determinism & independence ----------
def test_same_seed_gives_identical_output():
    bonds = generate_bonds(n=1500, seed=5)
    a = Valuator(seed=42).fit(bonds).value(make_demo_input())
    b = Valuator(seed=42).fit(bonds).value(make_demo_input())
    pd.testing.assert_frame_equal(a, b)


def test_batch_result_equals_one_by_one():
    """A bond's valuation must not depend on which other bonds are in the batch."""
    demo = make_demo_input()
    batch = fitted().value(demo)
    for i in range(len(demo)):
        single = fitted().value(demo.iloc[[i]].reset_index(drop=True))
        pd.testing.assert_frame_equal(batch.iloc[[i]].reset_index(drop=True), single)


# ---------- abstain / flag behaviour ----------
def test_unknown_rating_and_extreme_tenor_abstain():
    bad = pd.DataFrame([
        dict(bond_id="a", rating="CCC", tenor_years=5, coupon_pct=12, sector="tech", issue_size_cr=200, is_liquid=True),
        dict(bond_id="b", rating="AA", tenor_years=50, coupon_pct=8, sector="bank", issue_size_cr=200, is_liquid=True),
    ])
    out = fitted().value(bad)
    assert (out["confidence"] == "ABSTAIN").all()
    assert out["price"].isna().all()


def test_missing_data_widens_the_range():
    full = dict(bond_id="x", rating="BBB", tenor_years=6, coupon_pct=9, sector="tech", issue_size_cr=200, is_liquid=False)
    partial = {k: v for k, v in full.items() if k != "sector"}
    a = fitted().value(pd.DataFrame([full])).iloc[0]
    b = fitted().value(pd.DataFrame([partial])).iloc[0]
    assert b["confidence"] == "LOW" and a["confidence"] == "OK"


# ---------- adversarial garbage: never crash, never lie about order ----------
num = st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=True))
row = st.fixed_dictionaries({
    "rating": st.one_of(st.sampled_from(["AAA", "AA", "A", "BBB", "BB", "B", " bb ", "ccc", ""]), st.text(max_size=6)),
    "tenor_years": num, "coupon_pct": num, "issue_size_cr": num, "days_since_trade": num,
    "sector": st.one_of(st.none(), st.text(max_size=6), st.sampled_from(["bank", "tech", "energy"])),
    "is_liquid": st.one_of(st.none(), st.booleans()),
})


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(rows=st.lists(row, min_size=1, max_size=8))
def test_garbage_input_never_crashes_and_stays_consistent(rows):
    out = fitted().value(pd.DataFrame(rows))
    assert len(out) == len(rows)
    assert set(out["confidence"]) <= ALLOWED
    priced = out["price"].notna()
    assert np.isfinite(out.loc[priced, ["price", "price_lo", "price_hi"]].to_numpy()).all()
    assert (out.loc[priced, "price_lo"] <= out.loc[priced, "price"]).all()
    assert (out.loc[priced, "price"] <= out.loc[priced, "price_hi"]).all()
    assert out.loc[~priced, "confidence"].isin({"ABSTAIN", "UNPRICEABLE"}).all()