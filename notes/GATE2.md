# Gate 2 — PSI/KS data-drift detector

20 Aug 2026.

## Correctness, checked directly

Seven tests (`tests/test_drift.py`): PSI near-zero on same-distribution draws, clearly
elevated (and correctly ordered by magnitude) on shifted-mean and shifted-variance draws,
KS correctly quiet and correctly triggered on the same cases.

## A real bug found on real data, not synthetic tests

Ran the detector on the actual mid-stream dip window Gate 0 found (stream rows
10,000-12,000, where a fixed model's accuracy dropped to ~0.63). Three of five features -
`vicprice`, `vicdemand`, `transfer` - came back with PSI exactly 0.0000, which read as
"confirmed no drift." That was wrong. Checked the training baseline directly: these three
features are **exactly constant** (one unique value across all 9,062 training rows) in the
earliest slice of the data - consistent with the documented reason ELEC2 drifts at all,
Victoria's connection to the market likely wasn't active yet. Quantile-based binning
collapses to nothing on zero-variance data, and the naive PSI formula silently divides that
into a formula that evaluates to 0.0 - the exact opposite of what's actually happening,
which is the most dramatic drift PSI could ever be asked to describe: a feature going from
constant to variable.

Fixed: `psi()` now returns NaN when the baseline has too little variance to define
meaningful bins, and `check_features()` treats NaN as "PSI unavailable, defer to KS" rather
than folding it into the same False as "measured and found stable." Regression test added
(`test_psi_is_nan_not_zero_for_constant_baseline`) so this can't silently regress.

Re-run on the same real dip window post-fix: all five features now correctly flagged via
KS, PSI honestly reports "undefined" rather than a wrong number for the three constant-
baseline features. `drift_flag` (PSI-or-KS) is true across the board, matching what Gate 0
already showed was real, substantial instability in that window.

This is the concrete argument for running two detection methods instead of one: PSI's
binning approach has a real, findable edge case that KS's CDF-based approach doesn't share.
Neither method's failure mode is obvious from its formula alone - it took hitting real data
to find it.
