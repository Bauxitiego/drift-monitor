# Concept drift detector (ADWIN)

20 August 2026

## Tests

There are three tests in `tests/test_concept_drift.py`. In the first one, the accuracy of a synthetic series decreases at
sample 500, and the detector gives its first signal at sample 575. A delay is expected, because the detector needs
samples after the change. In the second one, the series is stable and the detector gives almost no signals. The third one
verifies that `reset()` clears the complete state.

The last test found an error. `reset()` cleared the detector and the list of changes, but not the number of samples
(`n_seen`). After a reset, the monitor would have reported a wrong count. This was corrected.

## Sensitivity on ELEC2

ADWIN was applied to the 36,250 predictions of the fixed model with the default sensitivity of the library
(delta = 0.002). It detected 69 changes, one for every 525 samples on average. The changes are more frequent at the
beginning, and the first 20 are before sample 10,208.

In order to see if this depends on the parameter, delta was reduced down to 0.000002. With the lowest sensitivity, 25
changes were still detected. This is consistent with the variation of the accuracy described in
[`01-confirm-drift.md`](01-confirm-drift.md).

The default value was kept. The retraining step has a minimum interval between two trainings, so 69 signals do not
produce 69 new models.
