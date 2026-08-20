"""ELEC2 (OpenML id 151), loaded and sorted chronologically.

A random train/test split would hide the entire point of this project - drift is a property
of the time ordering, and shuffling erases it. Everything downstream reads from here so the
same chronological order is used everywhere, not re-derived per script.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import openml
import pandas as pd

CACHE = Path(__file__).resolve().parent.parent / "data" / "electricity.parquet"
FEATURES = ["nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]


def load() -> pd.DataFrame:
    """Sorted by (date, period) - the dataset's own real time ordering, not row order,
    which is not guaranteed to be the same thing."""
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
    """First `train_frac` of the real time-ordered data is training; everything after is
    the simulated live stream. No shuffling anywhere in this function."""
    n_train = int(len(df) * train_frac)
    return df.iloc[:n_train].reset_index(drop=True), df.iloc[n_train:].reset_index(drop=True)
