# Yubi Challenge - Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Estimates the price of rarely traded bonds and returns an **honest price range**:
if we promise a 90% range, about 90% of true prices fall inside it.

## Run it (one command, ~25 seconds)

    make run                         # Linux / Mac / Docker
    python -m src.run_all            # same thing, e.g. on Windows without make

With Docker:

    docker build -t yubi-valuation .
    docker run --rm yubi-valuation

Note: the Dockerfile is provided but has not been verified locally. Verified run path: `python -m src.run_all`.
Tests (14 tests, ~5 seconds):

    make test        # or:  python -m pytest -q

Speed numbers: `python -m src.benchmark`

Setup for local runs: Python 3.13 or newer, then `pip install -r requirements.txt`
(every dependency is pinned to an exact version).

## What happens when we run it

    bonds with known spreads (synthetic market, fixed seed)
        -> features (rating, tenor, sector, size, liquidity)
        -> LightGBM quantile models: low / middle / high spread
        -> conformal calibration (CQR + per-rating "Mondrian" correction)
        -> spread range -> price range (discount cash flows at benchmark + spread)
        -> flags: OK / LOW (widened) / ABSTAIN (refuse) / UNPRICEABLE

Outputs: `results/metrics.csv`, `results/calibration.png`, `results/valuations.csv`.

## Value our own bonds

    python -m src.valuate --input my_bonds.csv --output results/out.csv --alpha 0.1

Required columns: `rating, tenor_years, coupon_pct`.
Optional: `sector, issue_size_cr, days_since_trade, is_liquid` (missing values are allowed).

## Layout

    src/data_gen.py       synthetic bond market with a known true rule
    src/baseline.py       rating-bucket baseline + train/calibration/test split
    src/features.py       bond -> numeric features
    src/quantile_model.py LightGBM low/middle/high spread models
    src/conformal.py      conformal calibration (global and Mondrian)
    src/pricing.py        spread -> price, benchmark curve
    src/valuate.py        user-facing valuation, flags, abstain logic
    src/evaluate.py       repeated-split honesty evaluation + calibration chart
    src/run_all.py        the one-command pipeline
    src/benchmark.py      latency / throughput
    tests/                pytest + Hypothesis invariant tests

## Known limits

- Data is synthetic (no real market data was available); the benchmark curve is made up.
- Pricing is simplified: even payment spacing, no accrued interest, no holiday calendars.
- Tree models cannot extrapolate, so unknown ratings and very long maturities are refused.
- Coverage guarantees assume new bonds resemble the calibration data (exchangeability).
- Illiquid bonds are slightly under-covered on average at the 90% level (see SUBMISSION.md).