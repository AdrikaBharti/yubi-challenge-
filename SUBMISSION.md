# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** [Adrika Bharti]
**Institution & Roll Identifier:** [VIT-AP University | 23BCE7968]
**GitHub Repository Link:** [https://github.com/AdrikaBharti/yubi-challenge-]
**Target Commit Hash:** [91eef8841d0975b718b187cdce225b37af774696]

## 1. Problem Definition
Rarely traded bonds have no reliable price. The system must output a point price plus a range whose stated confidence is honest: a 90% range should contain the true price about 90% of the time, and be as narrow as that allows.

## 2. Solution Approach with Use Case
A desk analyst runs `python -m src.valuate --input bonds.csv`:
1. Input is cleaned (bad text, infinities, missing optional fields).
2. A model predicts a low/middle/high credit spread.
3. Conformal calibration widens the range to hit the promised coverage.
4. Spreads convert to prices; each bond gets a flag: OK, LOW (widened), ABSTAIN (refused), UNPRICEABLE.

Trade-offs:
- **Predict spread, not price:** spreads are comparable across bonds, and price is monotone in spread.
- **Synthetic data:** no real data was available; a known true rule lets calibration be proven.
- **Conformal over parametric intervals:** distribution-free guarantee, at the cost of assuming exchangeability.
- **Abstain over extrapolate:** a refusal beats a confident wrong price.

## 3. User Interface
Command line and CSV in/out, plus `results/calibration.png` (promised vs actual coverage).

## 4. System Architecture & Technical Approach
Model: spread s = f(x) + ε, with noise growing with rating risk, tenor and illiquidity. LightGBM fits quantiles at α/2, 0.5, 1−α/2 (tabular data, heteroscedastic noise). Conformalized Quantile Regression: on a held-out calibration set, score E = max(q_lo − y, y − q_hi); with Q the ⌈(n+1)(1−α)⌉/n empirical quantile, the interval [q_lo − Q, q_hi + Q] covers with probability ≥ 1−α under exchangeability. Mondrian calibration computes Q per rating (groups under 30 bonds fall back to the global Q). Price = Σ cashflow / (1 + y/2)^(2t), with y = Nelson-Siegel benchmark + spread. Price strictly falls as spread rises, so interval endpoints map directly and coverage carries over to prices.

## 5. Invariants, Concurrency & Edge Conditions
Tested (14 tests, including Hypothesis property tests):
- low ≤ middle ≤ high in spread and price space.
- Par bond prices at exactly 100; price strictly decreasing in spread; higher coupon gives higher price.
- Coverage on a fresh, unseen market is near 90%; price coverage equals spread coverage.
- Same seed gives byte-identical output; a bond's result is independent of the batch.
- Random garbage (NaN, infinity, nonsense text, negative values) never crashes and never produces unordered or non-finite prices.
- Unknown rating or tenor above 1.5× training maximum abstains; missing data widens the range.

## 6. Empirical Benchmarks & Performance Metrics
Setup: 5,000 synthetic bonds (seed 42); 60/20/20 train/calibration/test; averages over 10 random splits; LightGBM 300 trees, 15 leaves, learning rate 0.05.

| 90% range | Coverage | Width (bps) |
|---|---|---|
| Raw quantile model | 0.835 | 126 |
| Conformal (global) | 0.902 | 148 |
| Conformal + Mondrian | 0.908 | 153 |

At 95% and 80% promises, conformal gave 0.948/0.804 (global) and 0.954/0.809 (Mondrian). Rating-bucket baseline (one split): MAE 42.7 bps, width 182 bps, AAA and B coverage 0.86–0.87. Quantile model MAE: 35.5 bps; price MAE about 2 points per 100. Rating B coverage: 0.85 (global) vs 0.92 (Mondrian).
Speed (`python -m src.benchmark`): Speed (Windows 11, Python 3.13.2): training + calibration on 5,000 bonds 0.36 s; batch valuation 12,029 bonds/s; single-bond latency p50 6.4 ms, p99 9.8 ms.

## 7. Trade-Off Analysis & Scalability Limits
- Honest coverage costs width (126 → 148 bps).
- Illiquid bonds remain slightly under-covered at 90% (0.878 global, 0.886 Mondrian): calibrating by rating × liquidity is the fix, not yet implemented.
- Guarantees assume no regime change; rolling (adaptive) recalibration is the planned remedy.
- Trees cannot extrapolate, hence abstain rules.
- At 10× scale, the bottlenecks are the Python per-bond loops (pricing and flagging); remedy: vectorize or compile them, and serve the model behind a batch API.

## 8. AI Assistance Audit Log

I used Claude (Anthropic) during development to get help with initial code structure, explanations, and debugging. However, I reviewed the generated code and tested the outputs before using them in the project. During this process, I identified and fixed the following issues:

- **Target Leakage:** While checking how the data was generated, I noticed that the coupon value was calculated using the actual spread. Including it as a model feature could lead to data leakage and give misleading results. So, I excluded the coupon from the input features.

- **Handling Unknown Ratings:** During output testing, I found that a CCC-rated bond was getting a surprisingly high price of 120 despite having a spread of 54 bps. On investigating, I found that the model was not handling unknown or missing ratings safely. I added an ABSTAIN rule for such cases and included a regression test to prevent the same issue from happening again.

- **Python Environment Compatibility:** Initially, Claude suggested using Python 3.11, but the pinned NumPy version required Python 3.12 or above. I checked the dependency requirements, identified the mismatch, and rebuilt the environment with a compatible Python version.