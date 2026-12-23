"""Train a model at the end of every block and record where each one is correct."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class Table:
    """`packed[g]` has one bit for each row of the stream, which is 1 when the model trained at
    the end of block g - 1 is correct. `score[g, j]` is its number of correct rows in block j.
    Rows before the training of the model are 0 and should not be used."""
    packed: np.ndarray
    score: np.ndarray
    block: int
    first: int
    n_blocks: int

    def correct(self, g: int, j: int) -> np.ndarray:
        """Correct predictions of model g in block j."""
        a = j * self.block
        lo = a // 8
        bits = np.unpackbits(self.packed[g - self.first, lo:(a + self.block + 7) // 8])
        return bits[a - 8 * lo:a - 8 * lo + self.block].astype(bool)


def make_model(name: str, seed: int = 0):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    return RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=1)


def _column(X, y, g, block, window, model, seed):
    end = g * block
    ok = np.zeros(len(y), dtype=bool)
    Xt, yt = X[end - window:end], y[end - window:end]
    if len(np.unique(yt)) == 1:
        ok[end:] = y[end:] == yt[0]
    else:
        ok[end:] = make_model(model, seed).fit(Xt, yt).predict(X[end:]) == y[end:]
    return np.packbits(ok), ok.reshape(-1, block).sum(axis=1).astype(np.int32)


def build(X, y, block: int, window: int, model: str, seed: int = 0, jobs: int = -1) -> Table:
    n_blocks = len(y) // block
    X, y = X[:n_blocks * block], y[:n_blocks * block]
    first = -(-window // block)
    out = Parallel(n_jobs=jobs)(
        delayed(_column)(X, y, g, block, window, model, seed) for g in range(first, n_blocks))
    return Table(np.stack([o[0] for o in out]), np.stack([o[1] for o in out]), block, first, n_blocks)
