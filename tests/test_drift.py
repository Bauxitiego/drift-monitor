"""Gate 2: PSI and KS have to be right before either gets trusted as the only signal
watching a live system - checked against known same/different distributions directly,
not assumed correct because the formula looks standard."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from drift import ks_drift, psi  # noqa: E402


def test_psi_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    baseline = rng.normal(0, 1, 5000)
    current = rng.normal(0, 1, 5000)
    assert psi(baseline, current) < 0.05


def test_psi_elevated_for_shifted_mean():
    rng = np.random.default_rng(1)
    baseline = rng.normal(0, 1, 5000)
    current = rng.normal(1.5, 1, 5000)
    assert psi(baseline, current) > 0.25


def test_psi_elevated_for_different_variance():
    rng = np.random.default_rng(2)
    baseline = rng.normal(0, 1, 5000)
    current = rng.normal(0, 3, 5000)
    assert psi(baseline, current) > 0.2


def test_psi_increases_monotonically_with_shift_magnitude():
    """A real, meaningful property beyond pass/fail at one threshold: more drift should
    read out as a bigger number, not just cross a line somewhere."""
    rng = np.random.default_rng(3)
    baseline = rng.normal(0, 1, 5000)
    small_shift = psi(baseline, rng.normal(0.3, 1, 5000))
    large_shift = psi(baseline, rng.normal(2.0, 1, 5000))
    assert small_shift < large_shift


def test_ks_no_drift_for_same_distribution():
    rng = np.random.default_rng(4)
    baseline = rng.normal(0, 1, 2000)
    current = rng.normal(0, 1, 2000)
    _, is_drift = ks_drift(baseline, current)
    assert not is_drift


def test_ks_flags_real_shift():
    rng = np.random.default_rng(5)
    baseline = rng.normal(0, 1, 2000)
    current = rng.normal(1.0, 1, 2000)
    _, is_drift = ks_drift(baseline, current)
    assert is_drift


def test_psi_is_nan_not_zero_for_constant_baseline():
    """Regression test for a real bug found on ELEC2: vicprice/vicdemand/transfer are
    exactly constant in the earliest training slice (before that interconnector was
    active). Quantile binning collapses to nothing, and the naive formula silently
    returned 0.0 - reading as "confirmed no drift" for a feature going from constant to
    variable, the worst possible thing PSI could get wrong. Must return NaN, not 0.0, so
    a caller can't mistake "undefined" for "measured and stable"."""
    baseline = np.zeros(500)
    current = np.random.default_rng(6).normal(0, 1, 500)
    result = psi(baseline, current)
    assert np.isnan(result), f"expected NaN for a constant baseline, got {result}"
