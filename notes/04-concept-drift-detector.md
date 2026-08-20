# Concept-drift detector (ADWIN)

20 Aug 2026.

## Correctness, checked directly

Three tests (`tests/test_concept_drift.py`): fires shortly after a real, synthetic accuracy
collapse (change point at 500, first fire at 575 - a real detector can only ever lag the true
change, and 75 samples is a reasonable delay, not a red flag), stays essentially quiet on a
stable series with no real change, and a reset actually clears all state. That last one
caught a real bug before it shipped: `reset()` cleared the detector and the drift-point
history but not `n_seen`, so a monitor that got reset mid-run would report a wrong sample
count from then on. Fixed and covered by its own test.

## Sensitivity check against the real ELEC2 accuracy stream

Fed the fixed model's real per-sample correctness (36,250 predictions) through ADWIN at its
default sensitivity. First look at the output was alarming - the first 20 drift points all
land before index 10,208, which looked like it might be firing on nearly every window. The
real count: 69 fires across the whole stream, roughly one every 525 samples on average, just
front-loaded rather than evenly spread. Checked at several sensitivity settings (delta from
0.002 down to 0.000002) to see whether this was a tuning artifact - even at the least
sensitive setting tested, ADWIN still found 25 genuine change points. There's a real,
persistent floor of instability in this data no amount of retuning erases, consistent with
Gate 0's finding of substantial volatility throughout the stream, not confined to one clean
dip.

Kept the library's default sensitivity (delta=0.002, not tuned away from without a specific
reason to). 69 triggers over 36,250 samples is a usable signal for a retrain trigger, not
noise to filter out - the retrain pipeline adds its own minimum-interval spacing between
actual retrains regardless, the normal way a real system avoids thrashing on a sensitive
detector, not a workaround for one that's wrong.
