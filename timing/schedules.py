"""Accuracy of retraining schedules.

A schedule is a set of blocks. The model trained at the end of block g - 1 is used from block g until
the next retraining. All the schedules start with the model of block `first`.
"""
from __future__ import annotations

import numpy as np

from table import Table


def correct_rows(table: Table, retrain: np.ndarray) -> np.ndarray:
    """Correct rows of each schedule. `retrain` is a boolean array [schedules, blocks], where the
    blocks start at `table.first`. The first column is ignored."""
    size = table.n_blocks - table.first
    index = np.arange(size)
    active = np.maximum.accumulate(np.where(retrain, index, 0), axis=1)
    return table.score[active, index + table.first].sum(axis=1)


def rows(table: Table) -> int:
    return (table.n_blocks - table.first) * table.block


def to_mask(table: Table, times) -> np.ndarray:
    mask = np.zeros((1, table.n_blocks - table.first), dtype=bool)
    mask[0, np.asarray(times, dtype=int) - table.first] = True
    return mask


def random_masks(size: int, k: int, draws: int, rng: np.random.Generator, wait: int = 0) -> np.ndarray:
    """k random blocks in each schedule, without the first one. There are at least `wait` blocks
    between two retrainings, and also before the first one."""
    free = size - 1 - k * wait
    order = np.sort(rng.random((draws, free)).argpartition(k - 1, axis=1)[:, :k], axis=1)
    mask = np.zeros((draws, size), dtype=bool)
    np.put_along_axis(mask, order + 1 + wait * np.arange(1, k + 1), True, axis=1)
    return mask


def shifted_masks(mask: np.ndarray) -> np.ndarray:
    """All the circular shifts of one schedule, without the original."""
    ring = mask[0, 1:]
    out = np.zeros((len(ring) - 1, len(ring) + 1), dtype=bool)
    for s in range(1, len(ring)):
        out[s - 1, 1:] = np.roll(ring, s)
    return out


def fixed_masks(size: int, k: int, starts: int = 50) -> np.ndarray:
    """k retrainings with equal distances, for several starting points."""
    mask = np.zeros((starts, size), dtype=bool)
    for i, offset in enumerate((np.arange(starts) + 0.5) / starts):
        mask[i, 1 + ((np.arange(k) + offset) * (size - 1) / k).astype(int)] = True
    return mask


def best_possible(table: Table, k_max: int, wait: int = 0) -> np.ndarray:
    """Correct rows of the best schedule with exactly k retrainings, for k = 0 ... k_max. There are
    at least `wait` blocks between two retrainings, as in `random_masks`."""
    size = table.n_blocks - table.first
    total = np.concatenate([np.zeros((size, 1)), table.score[:, table.first:].cumsum(axis=1)], axis=1)
    # gain[h, g] = correct rows of model h in the blocks from h to g - 1
    gain = total - total[np.arange(size), np.arange(size)][:, None]
    gain[np.tril_indices(size, 0, size + 1)] = -np.inf
    step = gain[:, :size].copy()
    step[np.tril_indices(size, wait, size)] = -np.inf
    best = np.full(size, -np.inf)
    best[0] = 0.0
    out = [best[0] + gain[0, size]]
    for _ in range(k_max):
        best = (best[:, None] + step).max(axis=0)
        out.append((best + gain[:, size]).max())
    return np.array(out)
