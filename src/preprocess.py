import pandas as pd
import numpy as np


def load_and_clean(filepath):
    df = pd.read_csv(filepath, parse_dates=["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Drop duplicates and handle missing values
    df.drop_duplicates(subset="date", inplace=True)
    df["sales"] = df["sales"].fillna(df["sales"].median())

    # Remove outliers using IQR
    Q1, Q3 = df["sales"].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    df = df[df["sales"].between(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)]

    # Add time-based features for regression
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["time_index"] = np.arange(len(df))

    print(f"Loaded {len(df)} records. Missing values: {df.isnull().sum().sum()}")
    return df
