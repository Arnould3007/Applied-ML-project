"""Load carclaims.csv and apply the agreed cleaning steps (see reports/data_audit.md).

The raw file is never modified. Two decisions are still open, so they are switches:
  age_zero="flag" (default): Age = 0 becomes missing and a 0/1 column `age_zero` is added.
  age_zero="keep": Age = 0 is left untouched.
  drop_vehicle_category=False (default): keep VehicleCategory. True drops it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "carclaims.csv"
TARGET = "FraudFound"


def load_raw(path=RAW_PATH):
    return pd.read_csv(path)


def clean(df, age_zero="flag", drop_vehicle_category=False):
    if age_zero not in ("flag", "keep"):
        raise ValueError("age_zero must be 'flag' or 'keep'")
    df = df.copy()

    # PolicyNumber is the row number, sorted by year: it would leak the time order.
    df = df.drop(columns=["PolicyNumber"])

    # The invalid code "0" (one claim) is not a day or a month: treat it as missing.
    for col in ("DayOfWeekClaimed", "MonthClaimed"):
        df[col] = df[col].replace("0", np.nan)

    if age_zero == "flag":
        is_zero = df["Age"].eq(0)
        df["age_zero"] = is_zero.astype(int)
        df["Age"] = df["Age"].mask(is_zero)

    if drop_vehicle_category:
        df = df.drop(columns=["VehicleCategory"])
    return df


def load_xy(**options):
    """Return the cleaned predictors X and the 0/1 target y (1 = fraud)."""
    df = clean(load_raw(), **options)
    y = df[TARGET].eq("Yes").astype(int)
    X = df.drop(columns=[TARGET])
    return X, y


if __name__ == "__main__":
    raw = load_raw()
    for options in ({}, {"age_zero": "keep"}, {"drop_vehicle_category": True}):
        X, y = load_xy(**options)
        print(options or "defaults", "->", X.shape, "| frauds:", int(y.sum()),
              "| Age missing:", int(X["Age"].isna().sum()),
              "| invalid claim codes left:", int((X[["DayOfWeekClaimed", "MonthClaimed"]] == "0").sum().sum()),
              "| has PolicyNumber:", "PolicyNumber" in X.columns,
              "| has VehicleCategory:", "VehicleCategory" in X.columns)
    assert (raw["Age"] == 0).sum() == 320 and "PolicyNumber" in raw.columns, "raw data must stay untouched"
