"""ADWIN should detect a known change and give almost no signals on a stable series."""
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

    assert monitor.drift_points, "ADWIN did not detect the decrease in accuracy"
    first_fire = monitor.drift_points[0]
    # The detection is after the change, with a limited delay.
    assert 500 < first_fire < 800, f"fired at {first_fire}, expected shortly after 500"


def test_stays_quiet_on_a_stable_series():
    rng = np.random.default_rng(1)
    stream = rng.binomial(1, 0.85, 1000)

    monitor = ConceptDriftMonitor()
    for x in stream:
        monitor.update(bool(x))

    assert len(monitor.drift_points) <= 1, \
        f"fired {len(monitor.drift_points)} times on a stable series"


def test_reset_clears_history():
    monitor = ConceptDriftMonitor()
    for x in [1, 1, 1, 0, 0, 0] * 50:
        monitor.update(bool(x))
    monitor.reset()
    assert monitor.drift_points == []
    assert monitor.n_seen == 0
