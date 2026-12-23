"""Apply the method to synthetic streams without changes and with four changes.

Without changes, the p-values should be below 0.05 in about 5% of the cases.
"""
from __future__ import annotations

import json

import numpy as np
from joblib import Parallel, delayed

import detectors
import schedules
import streams
from run import RESULTS, evaluate
from table import build

STREAMS = 100
# In streams without changes the default values give few alarms, so more sensitive ones are used.
SENSITIVE = {"ADWIN": 0.2, "DDM": 2.0, "EDDM": 0.94, "FHDDM": 1e-2, "HDDM-A": 0.05, "HDDM-W": 0.05,
             "Page-Hinkley": 10.0, "KS": 0.05, "PSI": 0.1}


def one(seed: int, changing: bool) -> list[dict]:
    rng = np.random.default_rng(1_000 + seed)
    changes = [int(c) for c in np.arange(4_000, 20_000, 4_000) + rng.integers(-1_000, 1_000, 4)]
    X, y = streams._synthetic(changes if changing else [], seed=seed + (500 if changing else 0))
    table = build(X, y, 100, 1_000, "logistic", jobs=1)
    size = table.n_blocks - table.first
    best = {g: schedules.best_possible(table, (size - 1) // (g + 1), g) for g in (0, 4, 10, 14)}
    out = []
    for name in detectors.PARAMETERS:
        value = detectors.PARAMETERS[name][0] if changing else SENSITIVE[name]
        for wait in (0, 10):
            r = evaluate(table, X, name, value, 1_000, wait, best, seed)
            r.pop("times")
            out.append(r | {"wait": wait * 100, "stream": seed, "changing": changing})
    return out


if __name__ == "__main__":
    rows = Parallel(n_jobs=8)(delayed(one)(s, c) for c in (False, True) for s in range(STREAMS))
    rows = [r for group in rows for r in group]
    (RESULTS / "calibration.json").write_text(json.dumps(rows, default=float))
    for changing in (False, True):
        for wait in (0, 1_000):
            for name in detectors.PARAMETERS:
                r = [x for x in rows if x["changing"] == changing and x["wait"] == wait
                     and x["detector"] == name and x["k"] >= 1 and x.get("timing_score") is not None]
                if r:
                    print(f"changes {changing!s:5} wait {wait:4} {name:13} streams {len(r):3}  "
                          f"p<0.05 {np.mean([x['p_random'] < 0.05 for x in r]):.2f}  "
                          f"shifted {np.mean([x['p_shifted'] < 0.05 for x in r]):.2f}  "
                          f"median score {np.median([x['timing_score'] for x in r]):.2f}  "
                          f"median k {np.median([x['k'] for x in r]):.0f}")
