"""Turn a bond table into the numbers the model learns from."""
import numpy as np
import pandas as pd

SECTOR_LIST = ["bank", "infra", "tech", "energy", "retail"]

# NOTE: 'coupon_pct' is deliberately NOT here. In our fake data it is computed
# from the true spread, so using it would be cheating ("target leakage").
FEATURE_COLUMNS = (
    ["rating_num", "tenor_years", "log_issue_size", "days_since_trade", "is_liquid"]
    + [f"sector_{s}" for s in SECTOR_LIST]
)


def build_features(df):
    X = pd.DataFrame(index=df.index)
    X["rating_num"] = df["rating_num"].astype(float)
    X["tenor_years"] = df["tenor_years"].astype(float)
    size = df["issue_size_cr"].astype(float)
    X["log_issue_size"] = np.log(size.where(size > 0))  # size <= 0 -> missing, not a crash
    X["days_since_trade"] = df["days_since_trade"].astype(float)
    X["is_liquid"] = df["is_liquid"].astype(float)  # may be missing (NaN)
    for s in SECTOR_LIST:  # fixed list => an unseen sector just becomes all zeros, no crash
        X[f"sector_{s}"] = (df["sector"] == s).astype(int)
    return X[FEATURE_COLUMNS]