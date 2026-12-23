"""Tests of the timing experiment."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "timing"))

import detectors  # noqa: E402
import schedules  # noqa: E402
import streams  # noqa: E402
from table import Table, build, make_model  # noqa: E402


@pytest.fixture(scope="module")
def changing():
    X, y = streams.load("synthetic_abrupt")
    return X, y, build(X, y, 100, 500, "logistic")


def small_table(seed: int, blocks: int = 9) -> Table:
    score = np.triu(np.random.default_rng(seed).integers(0, 50, (blocks, blocks)))
    return Table(np.zeros((blocks, 1), np.uint8), score, 100, 0, blocks)


def test_table_gives_the_same_accuracy_as_a_direct_simulation(changing):
    X, y, table = changing
    times = [31, 90, 155]
    n = table.n_blocks * 100
    correct, model = 0, make_model("logistic").fit(X[:500], y[:500])
    for j in range(5, table.n_blocks):
        if j in times:
            model = make_model("logistic").fit(X[j * 100 - 500:j * 100], y[j * 100 - 500:j * 100])
        correct += (model.predict(X[j * 100:(j + 1) * 100]) == y[j * 100:(j + 1) * 100]).sum()
    assert schedules.correct_rows(table, schedules.to_mask(table, times))[0] == correct
    assert schedules.rows(table) == n - 500


def test_correct_rows_match_the_scores(changing):
    table = changing[2]
    for g, j in [(5, 5), (5, 199), (57, 60), (120, 121)]:
        assert table.correct(g, j).sum() == table.score[g - table.first, j]


def test_correct_rows_when_the_block_is_not_a_multiple_of_8():
    ok = np.random.default_rng(0).random(300) < 0.5
    table = Table(np.packbits(ok)[None], ok.reshape(3, 100).sum(1)[None], 100, 0, 3)
    for j in range(3):
        assert (table.correct(0, j) == ok[j * 100:(j + 1) * 100]).all()


@pytest.mark.parametrize("seed", range(5))
def test_best_possible_matches_all_the_schedules(seed):
    table = small_table(seed)
    for wait, k_max in [(0, 4), (1, 4), (2, 2)]:
        best = schedules.best_possible(table, k_max, wait)
        for k in range(k_max + 1):
            values = [schedules.correct_rows(table, schedules.to_mask(table, list(t)))[0]
                      for t in itertools.combinations(range(1, 9), k)
                      if all(b - a > wait for a, b in zip((0, *t), t))]
            assert best[k] == max(values)


def test_controls_have_the_same_number_of_retrainings():
    rng = np.random.default_rng(0)
    for size, k in [(30, 1), (30, 7), (30, 29), (190, 60)]:
        masks = [schedules.random_masks(size, k, 200, rng), schedules.fixed_masks(size, k)]
        masks.append(schedules.shifted_masks(masks[0][:1]))
        for mask in masks:
            assert (mask.sum(axis=1) == k).all() and not mask[:, 0].any()


def test_random_blocks_are_uniform():
    mask = schedules.random_masks(21, 5, 40_000, np.random.default_rng(1))
    assert np.allclose(mask[:, 1:].mean(axis=0), 0.25, atol=0.01)


@pytest.mark.parametrize("name", list(detectors.PARAMETERS))
def test_detectors_find_a_large_increase_of_the_error(name):
    """The error rate goes from 5% to 60%, or the mean of the features changes by 3."""
    rng = np.random.default_rng(3)
    n, change = 8_000, 4_000
    X = rng.normal(size=(n, 3)) + 3.0 * (np.arange(n) >= change)[:, None]
    ok = rng.random(n) < np.where(np.arange(n) >= change, 0.4, 0.95)
    size = n // 100 - 5
    table = Table(np.tile(np.packbits(ok), (size, 1)), np.tile(ok.reshape(-1, 100).sum(1), (size, 1)),
                  100, 5, n // 100)
    # KS has 5% of false alarms in each comparison with the default value.
    value = 1e-6 if name == "KS" else detectors.PARAMETERS[name][0]
    times = detectors.run(table, X, name, value, 500)
    assert any(change // 100 < t <= change // 100 + 6 for t in times), times


def test_improvement_does_not_give_an_alarm():
    ok = np.random.default_rng(4).random(8_000) < np.where(np.arange(8_000) >= 4_000, 0.95, 0.4)
    table = Table(np.tile(np.packbits(ok), (75, 1)), np.zeros((75, 80), int), 100, 5, 80)
    for name in [d for d in detectors.PARAMETERS if d not in ("KS", "PSI")]:
        times = detectors.run(table, np.zeros((8_000, 1)), name, detectors.PARAMETERS[name][0], 500)
        assert not [t for t in times if 40 < t <= 46], (name, times)


def test_no_detector_uses_future_rows(changing):
    """Changing the rows after a block does not change the earlier alarms."""
    X, y, table = changing
    X2, y2 = X.copy(), y.copy()
    X2[10_000:], y2[10_000:] = 0.5 * X2[10_000:] + 2, 1 - y2[10_000:]
    other = build(X2, y2, 100, 500, "logistic")
    for name, values in detectors.PARAMETERS.items():
        a = [t for t in detectors.run(table, X, name, values[0], 500) if t <= 100]
        b = [t for t in detectors.run(other, X2, name, values[0], 500) if t <= 100]
        assert a == b, name


def test_random_blocks_keep_the_wait():
    """All the schedules with the minimum distance have the same probability."""
    masks = schedules.random_masks(12, 3, 60_000, np.random.default_rng(2), wait=2)
    seen, counts = np.unique(masks, axis=0, return_counts=True)
    valid = [c for c in itertools.combinations(range(1, 12), 3)
             if all(b - a >= 3 for a, b in zip((0, *c), c))]
    assert len(seen) == len(valid)
    assert counts.min() > 0.93 * 60_000 / len(valid)
