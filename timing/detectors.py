"""Run a detector on a stream and return the blocks where the model is retrained."""
from __future__ import annotations

import warnings

import numpy as np
from river import drift
from river.drift import binary
from scipy.stats import ks_2samp

from table import Table

# The first value of each list is the default. For KS and PSI it is the one of this repository.
PARAMETERS = {
    "ADWIN": [0.002, 0.00002, 0.0002, 0.02, 0.2],
    "DDM": [3.0, 2.0, 2.5, 4.0, 5.0],
    "EDDM": [0.9, 0.8, 0.85, 0.94, 0.97],
    "FHDDM": [1e-6, 1e-8, 1e-4, 1e-3, 1e-2],
    "HDDM-A": [0.001, 0.00001, 0.0001, 0.01, 0.05],
    "HDDM-W": [0.001, 0.00001, 0.0001, 0.01, 0.05],
    "Page-Hinkley": [50.0, 10.0, 25.0, 100.0, 200.0],
    "KS": [0.05, 1e-12, 1e-6, 0.001, 0.01],
    "PSI": [0.2, 0.1, 0.25, 0.5, 1.0],
}
RECENT = 500


def make_detector(name: str, value: float):
    if name == "ADWIN":
        return drift.ADWIN(delta=value)
    if name == "DDM":
        return binary.DDM(drift_threshold=value, warning_threshold=value * 2 / 3)
    if name == "EDDM":
        return binary.EDDM(beta=value, alpha=max(0.95, value + 0.01))
    if name == "FHDDM":
        return binary.FHDDM(confidence_level=value)
    if name == "HDDM-A":
        return binary.HDDMA(drift_confidence=value, warning_confidence=min(5 * value, 0.5))
    if name == "HDDM-W":
        return binary.HDDMW(drift_confidence=value, warning_confidence=min(5 * value, 0.5))
    return drift.PageHinkley(threshold=value, mode="up")


def minimum_wait(name: str, block: int, wait: int) -> int:
    """Blocks without a retraining between two retrainings. KS and PSI need RECENT new rows."""
    return wait + (-(-RECENT // block) - 1 if name in ("KS", "PSI") else 0)


def _error_alarm(detector, name: str, errors: np.ndarray) -> bool:
    for e in errors:
        before = detector.estimation if name == "ADWIN" else 0.0
        # FHDDM in river 0.25.0 looks for a decrease of its input, although its documentation says
        # that 1 is an error. It receives the correct predictions, as in the original paper.
        x = not e if name == "FHDDM" else e
        detector.update(float(x) if name in ("ADWIN", "Page-Hinkley") else bool(x))
        if detector.drift_detected and (name != "ADWIN" or detector.estimation > before):
            return True
    return False


def psi_max(reference: np.ndarray, recent: np.ndarray, bins: int = 10) -> float:
    """Largest PSI of the features. Features without variance in the reference are not used."""
    worst = 0.0
    for r, c in zip(reference.T, recent.T):
        edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            continue
        a = np.bincount(np.searchsorted(edges[1:-1], r, side="right"), minlength=len(edges) - 1)
        b = np.bincount(np.searchsorted(edges[1:-1], c, side="right"), minlength=len(edges) - 1)
        a, b = np.maximum(a / len(r), 1e-4), np.maximum(b / len(c), 1e-4)
        worst = max(worst, float(((b - a) * np.log(b / a)).sum()))
    return worst


def ks_min_p(reference: np.ndarray, recent: np.ndarray) -> float:
    """Smallest p-value of the features, with the Bonferroni correction."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = [ks_2samp(r, c, method="asymp").pvalue for r, c in zip(reference.T, recent.T)]
    return min(1.0, min(p) * len(p))


def run(table: Table, X: np.ndarray, name: str, value: float, window: int, wait: int = 0) -> list[int]:
    """`wait` is the number of blocks between the alarm and the training. The detector is not
    used during that time and restarts with the new model."""
    times: list[int] = []
    model, pending = table.first, None
    detector = None if name in ("KS", "PSI") else make_detector(name, value)
    for j in range(table.first, table.n_blocks - 1):
        if pending is None:
            if detector is not None:
                alarm = _error_alarm(detector, name, ~table.correct(model, j))
            else:
                end = (j + 1) * table.block
                # Only rows that arrived after the training of the model are compared.
                recent = X[max(end - RECENT, model * table.block):end]
                alarm = False
                if len(recent) >= RECENT:
                    reference = X[model * table.block - window:model * table.block]
                    alarm = (ks_min_p(reference, recent) < value if name == "KS"
                             else psi_max(reference, recent) > value)
            if alarm:
                pending = j + 1 + wait
        if pending is not None and j + 1 >= pending:
            model, pending = j + 1, None
            times.append(model)
            if detector is not None:
                detector = make_detector(name, value)
    return times
