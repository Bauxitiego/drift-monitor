# Data drift detector (PSI and KS)

20 August 2026

## Tests

There are seven tests in `tests/test_drift.py`. When two samples come from the same distribution, PSI is close to zero.
When the mean or the variance changes, PSI increases with the size of the change. The KS test was verified with the same
cases.

## Error found with the real data

The detector was applied to rows 10,000 to 12,000 of the stream, where the accuracy of the fixed model is about 0.63.
For three of the five features (`vicprice`, `vicdemand` and `transfer`), PSI was exactly 0.0000, which was interpreted
as no change.

This was incorrect. In the training data these three features have the same value in all the 9,062 rows. A possible
reason is that the connection with the market of Victoria was not active yet. PSI divides the training data into bins
with quantiles, and with a constant feature there is only one bin. In that case the formula gives zero, although the
feature changed from constant to variable.

The function `psi()` now returns NaN when the training data does not have enough variance to define the bins, and
`check_features()` uses only the KS test for that feature. The test `test_psi_is_nan_not_zero_for_constant_baseline`
covers this case.

After the correction, the KS test detects a change in the five features for the same rows, and PSI is reported as
undefined for the three constant ones. The KS test compares the cumulative distributions directly and does not need
bins. For this reason both methods are used.
