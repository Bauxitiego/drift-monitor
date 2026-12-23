"""Run the timing experiment.

    python timing/run.py            # all the streams
    python timing/run.py weather    # only the given streams

The results of each stream are saved in timing/results/<stream>.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import detectors
import schedules
import streams
from table import build

RESULTS = Path(__file__).resolve().parent / "results"
DRAWS = 9_999
WINDOW = 1_000


def controls(table, k: int, seed: int, wait: int = 0) -> dict:
    """Random, fixed and best possible schedules with k retrainings, as accuracies."""
    n, size = schedules.rows(table), table.n_blocks - table.first
    rng = np.random.default_rng(seed)
    draws = np.concatenate([schedules.correct_rows(table, schedules.random_masks(size, k, 1_111, rng, wait))
                            for _ in range(9)]) / n
    fixed = schedules.correct_rows(table, schedules.fixed_masks(size, k)) / n
    return {"random": draws, "fixed": fixed}


def evaluate(table, X, name, value, window, wait, best, seed=11) -> dict:
    n, size = schedules.rows(table), table.n_blocks - table.first
    times = detectors.run(table, X, name, value, window, wait)
    k = len(times)
    mask = schedules.to_mask(table, times)
    accuracy = schedules.correct_rows(table, mask)[0] / n
    row = {"detector": name, "value": value, "k": k, "accuracy": accuracy, "times": times}
    if k == 0:
        return row
    gap = detectors.minimum_wait(name, table.block, wait)
    c = controls(table, k, seed, gap)
    best = best[gap]
    shifted = schedules.correct_rows(table, schedules.shifted_masks(mask)) / n
    r = c["random"]
    row |= {
        "random_mean": r.mean(), "random_low": np.quantile(r, 0.025), "random_high": np.quantile(r, 0.975),
        "p_random": (1 + (r >= accuracy).sum()) / (len(r) + 1),
        "shifted_mean": shifted.mean(), "p_shifted": (1 + (shifted >= accuracy).sum()) / (len(shifted) + 1),
        "fixed_mean": c["fixed"].mean(), "fixed_low": c["fixed"].min(), "fixed_high": c["fixed"].max(),
        "best": best[k] / n, "k_max": (size - 1) // (gap + 1),
    }
    room = row["best"] - row["random_mean"]
    row["timing_score"] = (accuracy - row["random_mean"]) / room if room > 0 else None
    row["random_width"] = (row["random_high"] - row["random_mean"]) / room if room > 0 else None
    row["fixed_score"] = (row["fixed_mean"] - row["random_mean"]) / room if room > 0 else None
    return row


def baselines(table, y) -> dict:
    n, size = schedules.rows(table), table.n_blocks - table.first
    a, b = table.first * table.block, table.n_blocks * table.block
    labels = y[a:b]
    return {
        "never": schedules.correct_rows(table, np.zeros((1, size), bool))[0] / n,
        "every_block": schedules.correct_rows(table, np.ones((1, size), bool))[0] / n,
        "last_label": float((labels == y[a - 1:b - 1]).mean()),
        "majority": float((labels == np.bincount(y[:a]).argmax()).mean()),
    }


def setting(stream, X, y, model, window, seed, waits, values) -> dict:
    block = streams.BLOCK.get(stream, 100)
    t0 = time.time()
    table = build(X, y, block, window, model, seed)
    size = table.n_blocks - table.first
    gaps = {detectors.minimum_wait(name, block, w // block) for name in detectors.PARAMETERS for w in waits}
    best = {g: schedules.best_possible(table, (size - 1) // (g + 1), g) for g in gaps | {0}}
    jobs = [(name, v, w) for name, vs in detectors.PARAMETERS.items() for v in vs[:values] for w in waits]
    out = Parallel(n_jobs=4 if stream == "airlines" else 8, max_nbytes="1M")(
        delayed(evaluate)(table, X, name, v, window, w // block, best) for name, v, w in jobs)
    for row, (_, _, w) in zip(out, jobs):
        row["wait"] = w
    grid = sorted({k for k in np.unique(np.geomspace(1, size // 2, 14).astype(int))})
    curve = []
    for k in grid:
        c = controls(table, int(k), 5)
        r = c["random"]
        curve.append({"k": int(k), "random_mean": r.mean(), "random_low": np.quantile(r, 0.025),
                      "random_high": np.quantile(r, 0.975), "fixed_mean": c["fixed"].mean(),
                      "best": best[0][k] / schedules.rows(table)})
    print(f"{stream:28} {model:9} window {window} seed {seed}  {time.time() - t0:.0f} s", flush=True)
    return {"stream": stream, "source": streams.SOURCE[stream], "model": model, "window": window,
            "seed": seed, "blocks": size, "block": block, "baselines": baselines(table, y),
            "detectors": out, "curve": curve}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    names = sys.argv[1:] or streams.SYNTHETIC + streams.REAL
    for stream in names:
        X, y = streams.load(stream)
        out = []
        for model in ["logistic", "forest"]:
            out.append(setting(stream, X, y, model, WINDOW, 0, [0, 500, 1_000], 5))
            for window in [500, 2_000]:
                out.append(setting(stream, X, y, model, window, 0, [0, window], 1))
        for seed in [1, 2]:
            out.append(setting(stream, X, y, "forest", WINDOW, seed, [0, 1_000], 1))
        (RESULTS / f"{stream}.json").write_text(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
