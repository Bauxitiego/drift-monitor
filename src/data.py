"""Load ELEC2 (OpenML 151) in chronological order.

A random division would remove the changes over time. All the scripts read the data from
this module in order to use the same order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import openml
import pandas as pd

CACHE = Path(__file__).resolve().parent.parent / "data" / "electricity.parquet"
FEATURES = ["nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]


def load() -> pd.DataFrame:
    """Data sorted by (date, period). The order of the rows in the file is not guaranteed."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)

    ds = openml.datasets.get_dataset(151)
    df, *_ = ds.get_data()
    df = df.sort_values(["date", "period"]).reset_index(drop=True)
    df["label"] = (df["class"] == "UP").astype(int)

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE)
    return df


def chronological_split(df: pd.DataFrame, train_frac: float = 0.2):
    """The first `train_frac` of the data is used for training and the rest is the stream.
    The rows are not shuffled.
    """
    n_train = int(len(df) * train_frac)
    return df.iloc[:n_train].reset_index(drop=True), df.iloc[n_train:].reset_index(drop=True)
