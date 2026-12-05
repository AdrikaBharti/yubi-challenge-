
import numpy as np
import pandas as pd

RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B"]            # safest -> riskiest
BASE_SPREAD_BPS = [40, 60, 100, 170, 320, 520]            # typical extra yield per rating
SECTORS = {"bank": 0, "infra": 10, "tech": -5, "energy": 25, "retail": 35}  # sector add-on (bps)


def generate_bonds(n=5000, seed=42):
    rng = np.random.default_rng(seed)  # fixed seed => same data every run

    rating_num = rng.choice(len(RATINGS), size=n, p=[0.05, 0.15, 0.30, 0.30, 0.15, 0.05])
    sector = rng.choice(list(SECTORS), size=n)
    tenor = rng.uniform(1, 15, size=n)                    # years to maturity
    issue_size = rng.lognormal(mean=6, sigma=0.7, size=n)  # size in crore rupees

    # Illiquid bonds rarely trade
    is_liquid = rng.random(n) < 0.6
    days_since_trade = np.where(is_liquid, rng.integers(0, 5, n), rng.integers(30, 400, n))

    # --- THE TRUE RULE (our "secret formula") ---
    true_spread = (
        np.array(BASE_SPREAD_BPS)[rating_num]             # riskier rating -> bigger spread
        + 6.0 * tenor                                      # longer bond -> bigger spread
        + np.array([SECTORS[s] for s in sector])           # sector effect
        - 4.0 * np.log(issue_size)                         # bigger issues are slightly safer
        + np.where(is_liquid, 0.0, 30.0)                   # illiquidity premium
    )

    # Noise that is BIGGER for risky, long, illiquid bonds ("heteroscedastic")
    noise_sd = 5 + 8 * rating_num + 1.5 * tenor + np.where(is_liquid, 0.0, 15.0)
    spread = true_spread + rng.normal(0, noise_sd)

    coupon = np.round((7.0 + spread / 100) * 4) / 4        # coupon in %, nearest 0.25

    return pd.DataFrame({
        "bond_id": [f"BND{i:05d}" for i in range(n)],
        "rating": [RATINGS[i] for i in rating_num],
        "rating_num": rating_num,
        "sector": sector,
        "tenor_years": tenor.round(3),
        "coupon_pct": coupon,
        "issue_size_cr": issue_size.round(1),
        "days_since_trade": days_since_trade,
        "is_liquid": is_liquid,
        "spread_bps": spread.round(2),                     # <- the thing i want to predict
    })


if __name__ == "__main__":
    df = generate_bonds()
    df.to_csv("data/bonds.csv", index=False)
    print(df.head())
    print(f"\nSaved {len(df)} bonds to data/bonds.csv")
    print(df.groupby("rating", sort=False)["spread_bps"].agg(["count", "mean", "std"]).round(1))