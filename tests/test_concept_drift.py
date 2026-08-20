"""ADWIN has to actually detect a real change point, and stay quiet on a stable series,
before its signal gets wired into a retrain trigger - checked directly, not assumed because
it's a well-known algorithm."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from concept_drift import ConceptDriftMonitor  # noqa: E402


def test_fires_on_a_real_change_point():
    rng = np.random.default_rng(0)
    stream = list(rng.binomial(1, 0.9, 500)) + list(rng.binomial(1, 0.5, 500))

    monitor = ConceptDriftMonitor()
    for x in stream:
        monitor.update(bool(x))

    assert monitor.drift_points, "ADWIN never fired on a real accuracy collapse"
    first_fire = monitor.drift_points[0]
    # Detection always lags the true change point - a real detector can't know the future.
    # It should fire after it, and not absurdly late.
    assert 500 < first_fire < 800, f"fired at {first_fire}, expected shortly after 500"


def test_stays_quiet_on_a_stable_series():
    rng = np.random.default_rng(1)
    stream = rng.binomial(1, 0.85, 1000)

    monitor = ConceptDriftMonitor()
    for x in stream:
        monitor.update(bool(x))

    assert len(monitor.drift_points) <= 1, \
        f"fired {len(monitor.drift_points)} times on a stable series with no real change"


def test_reset_clears_history():
    monitor = ConceptDriftMonitor()
    for x in [1, 1, 1, 0, 0, 0] * 50:
        monitor.update(bool(x))
    monitor.reset()
    assert monitor.drift_points == []
    assert monitor.n_seen == 0
