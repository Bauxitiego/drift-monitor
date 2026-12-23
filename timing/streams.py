"""Load the streams in time order. Each function returns (X, y)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "timing"
INSECTS = ["abrupt", "gradual", "incremental", "incremental_abrupt", "reoccurring"]
REAL = ["electricity", "weather", "airlines", "rialto"] + [f"insects_{v}" for v in INSECTS]
SYNTHETIC = ["synthetic_stable", "synthetic_abrupt"]
SOURCE = {s: ("insects" if s.startswith("insects") else s) for s in REAL + SYNTHETIC}
BLOCK = {"airlines": 500}


def _codes(y) -> np.ndarray:
    return pd.factorize(np.asarray(y), sort=True)[0]


def _synthetic(changes: list[int], n: int = 20_000, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Linear classification with 10% label noise. The direction changes at the given rows."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 10))
    y = np.empty(n, dtype=int)
    for a, b in zip([0, *changes], [*changes, n]):
        y[a:b] = X[a:b] @ rng.normal(size=10) > 0
    flip = rng.random(n) < 0.10
    return X, np.where(flip, 1 - y, y)


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name == "synthetic_stable":
        return _synthetic([])
    if name == "synthetic_abrupt":
        return _synthetic([4_230, 8_170, 12_340, 16_080])
    if name == "electricity":
        # The date is not used, because it only increases and later values are never in the
        # training data.
        d = pd.read_csv(RAW / "electricity.csv")
        return d.drop(columns=["date", "class"]).to_numpy(float), _codes(d["class"])
    if name == "weather":
        X = pd.read_csv(RAW / "NEweather_data.csv", header=None)
        y = pd.read_csv(RAW / "NEweather_class.csv", header=None)[0]
        return X.to_numpy(float), _codes(y)
    if name == "rialto":
        X = pd.read_csv(RAW / "rialto.data", header=None, sep=r"\s+")
        return X.to_numpy(float), _codes((RAW / "rialto.labels").read_text().split())
    if name == "airlines":
        # The airports and the flight number are not used, because they have hundreds of values.
        lines = (RAW / "airlines.arff").read_text().splitlines()
        start = next(i for i, l in enumerate(lines) if l.lower().startswith("@data")) + 1
        d = pd.DataFrame([[v.strip() for v in l.split(",")] for l in lines[start:] if l.strip()],
                         columns=["airline", "flight", "origin", "destination", "day", "time",
                                  "length", "delay"])
        X = pd.concat([pd.get_dummies(d[["airline", "day"]]).astype(float),
                       d[["time", "length"]].astype(float)], axis=1)
        return X.to_numpy(float), _codes(d["delay"])
    d = pd.read_csv(RAW / f"{name.removeprefix('insects_')}.csv", header=None)
    return d.iloc[:, :-1].to_numpy(float), _codes(d.iloc[:, -1])
