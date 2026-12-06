
import numpy as np
import pandas as pd

SECTOR_LIST = ["bank", "infra", "tech", "energy", "retail"]


FEATURE_COLUMNS = (
    ["rating_num", "tenor_years", "log_issue_size", "days_since_trade", "is_liquid"]
    + [f"sector_{s}" for s in SECTOR_LIST]
)


def build_features(df):
    X = pd.DataFrame(index=df.index)
    X["rating_num"] = df["rating_num"].astype(float)
    X["tenor_years"] = df["tenor_years"].astype(float)
    size = df["issue_size_cr"].astype(float)
    X["log_issue_size"] = np.log(size.where(size > 0))  
    X["days_since_trade"] = df["days_since_trade"].astype(float)
    X["is_liquid"] = df["is_liquid"].astype(float)  
    for s in SECTOR_LIST:  
        X[f"sector_{s}"] = (df["sector"] == s).astype(int)
    return X[FEATURE_COLUMNS]