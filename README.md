# drift-monitor

A production-style MLOps pipeline on real streaming data with documented drift: serve a
model (FastAPI), detect when it's going stale with two different kinds of drift detection,
automatically retrain when triggered, and only promote the retrained model if it actually
beats the one it's replacing. Then answer the question the whole pipeline exists to answer.
See [`SPEC.md`](SPEC.md) for the full honest-novelty statement, and [`notes/`](notes/) for
what happened at each step, in order.

## Result, stated plainly

**Static (never retrained) beats both retraining strategies.** 0.7079 overall accuracy vs.
0.6627 (periodic) and 0.6667 (drift-triggered) on [ELEC2](https://www.openml.org/search?type=data&id=151),
the standard real concept-drift benchmark (Harries, 1999). Not because retraining is
pointless — segmented by stream third, all three are statistically tied during the actual
drift event. The gap opens entirely in the recovery period afterward: static *improves* on
its own earlier accuracy, while both retraining strategies get *worse* than they were during
the drift they were reacting to. The retrained models adapted to a transient regime and got
stuck there once the market partially reverted. See
[`notes/05-results.md`](notes/05-results.md) for the full mechanism, not just the numbers.

This is not "drift detection doesn't work." The detectors correctly identify real drift when
it happens (see `notes/03-data-drift-detector.md` and `notes/04-concept-drift-detector.md`).
The finding is narrower: automatically retraining in response to detected drift helps when
drift is persistent, and actively hurts when drift is transient or mean-reverting, because a
model that chases the most recent regime has no way to know when that regime has already
ended. A real system built on this data would want drift detection to trigger a review, not
an automatic retrain-and-promote.

## What this proves, and what it doesn't

PSI, the Kolmogorov-Smirnov test, and ADWIN (Bifet & Gavaldà, 2007, via `river`) are all
established techniques — nothing novel there. What's here: a genuine working pipeline, not a
notebook, on real chronological data with a documented, real reason to drift, with two real
bugs found and fixed by testing against that real data rather than only synthetic cases
(a degenerate zero-variance feature that made PSI silently report "no drift" for the most
dramatic drift possible, and a state-reset bug in the concept-drift monitor) — and an honest
empirical answer to whether the added complexity of automatic drift-triggered retraining
earns its keep, reported the direction it actually went rather than the direction that would
make a better story.

## Reproduce it

```bash
python3.12 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

./.venv/bin/python scripts/01_confirm_drift.py     # confirm real drift exists in ELEC2
./.venv/bin/python scripts/train_initial_model.py  # train the initial model
./.venv/bin/python scripts/02_verify_serving.py    # serving layer, verified end to end
./.venv/bin/pytest tests/                           # drift-detector correctness tests
./.venv/bin/python scripts/05_run_comparison.py     # the real result
```

## License

Apache 2.0. ELEC2 is a long-standing public benchmark (Harries, 1999); loaded live via the
`openml` package, not redistributed here.
