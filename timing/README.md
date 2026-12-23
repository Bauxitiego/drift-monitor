# Retraining at the moment of a drift alarm

A drift detector decides when a model is retrained. In order to evaluate this decision, each detector
is compared with random schedules that have the same number of retrainings.

This comparison is not new. Baier et al. (2021) used random retraining as a baseline for their own
detector, and Winter et al. (2023) included it in an appendix. Here it is applied to nine standard
detectors, with 9,999 random schedules for each case and the best possible schedule as a reference.

## Method

Nine streams from five sources are used: electricity prices, weather, airline delays, images of the
Rialto bridge, and five streams of insect sensors (Souza et al., 2020). Each stream is divided into
blocks of 100 rows, or 500 for the airline data. A model is trained at the end of every block with the last 1,000 rows, and its
predictions are recorded for the rest of the stream. With this table, the accuracy of any schedule
can be calculated without training again.

Seven detectors use the errors of the model: ADWIN, DDM, EDDM, FHDDM, HDDM-A, HDDM-W and Page-Hinkley,
from `river`. Two compare the inputs with the training data: the Kolmogorov-Smirnov test (KS) and the
Population Stability Index (PSI). Each one is evaluated with a logistic regression and a random
forest. The model is retrained at the moment of the alarm, or after waiting for 1,000 new rows.

The timing score is (detector - mean of random) / (best possible - mean of random). Its value is 0 for
random timing and 1 for the best possible schedule.

## Results

![Timing score in each stream](figures/timing-score.png)

Large points are medians and small points are individual settings. One setting, with a value of -3.1, is
outside the figure. KS and PSI with the wait are not shown.

| Streams | Detectors | Moment | Settings | Median timing score | Better than random | Above a fixed schedule |
|---|---|---|---|---|---|---|
| Insects | error | at the alarm | 70 | 0.15 | 5 | 26% |
| Insects | error | after 1,000 rows | 61 | 0.61 | 45 | 90% |
| Insects | inputs | at the alarm | 16 | 0.76 | 16 | 100% |
| Insects | inputs | after 1,000 rows | 16 | 0.68 | 15 | 100% |
| Other sources | error | at the alarm | 51 | 0.19 | 15 | 67% |
| Other sources | error | after 1,000 rows | 19 | 0.15 | 5 | 68% |

"Better than random" is the number of settings with a corrected p-value below 0.05 with random
schedules and a p-value below 0.05 with shifted ones. The fixed schedule has the same number of
retrainings at equal distances.

When the model is retrained at the moment of the alarm, the detectors based on the error are only slightly better
than random. In 36 of the 121 settings the accuracy is lower than the mean of the random schedules. In the insect streams most of them are below a fixed schedule. A probable
explanation is that the training window then contains mostly rows from before the change. With a wait of 1,000 rows, the median score in the insect
streams increases from 0.16 to 0.61 in the 61 settings that can be compared, and the median gain in
accuracy is 6.8 percentage points. The improvement appears in four of the five insect streams. In the incremental
one, the score does not change.

The wait does not improve the results in the other sources, where only 18 settings can be compared. In
the electricity and weather streams, no setting is significantly better than random after the
correction. The weather stream is short and its random interval is wide, so an effect cannot be excluded. In the Rialto stream, the
detectors retrain too frequently with the wait, and their timing cannot be evaluated.

Without the wait, KS and PSI have the highest median scores in the five insect streams. With it, their
median accuracy decreases by 4.7 points. In the other four sources they give an alarm at almost every opportunity with
the default parameters. In that case they are almost equal to a fixed schedule.

In most streams, retraining at every block has a similar or higher accuracy than all the detectors. The
detectors can reduce the number of retrainings, but they did not increase the accuracy.

All the values are in [`results/summary.txt`](results/summary.txt) and
[`results/main_settings.csv`](results/main_settings.csv).

## Verification

The method was applied to 100 synthetic streams without changes and 100 with four abrupt changes.
Without changes, between 2% and 16% of the p-values with random schedules are below 0.05, depending on the
detector. These streams use more sensitive parameters than the default ones, which give few alarms. The highest
value corresponds to DDM at the alarm, because its alarms are grouped. With shifted schedules its value is
4%. For EDDM at the alarm the values are 3% and 10%. For this reason, both tests are required.

With changes and a wait of 1,000 rows, the median score of ADWIN, FHDDM, HDDM-A, HDDM-W and Page-Hinkley is
between 0.89 and 0.94. The value is 0.74 for DDM, 0.44 for EDDM and 0.03 for KS. PSI does not give alarms.

In `river` 0.25.0, FHDDM gives an alarm when the mean of its input decreases, although the
documentation says that 1 represents an error. It receives the correct predictions here.

The plan was written before the experiment and changed twice. The first change was made after the synthetic
streams, and the second one after a review with access to some results. Both are described in
[`PLAN.md`](PLAN.md).

## Limitations

- Among the streams with measured data, the effect of the wait appears only in the insect streams, which come from the same experiment and
  share rows. It needs to be tested with other data.
- The window has a fixed size. A method that trains only with rows after the alarm was not evaluated.
- The labels are assumed to be available immediately. With a delay, the detectors based on the error could have
  lower results.
- Settings with fewer than 3 retrainings, or with more than half of the maximum number, are not included
  in the table: 25 of 162 at the alarm and 66 of 162 with the wait.
- The detectors use their default parameters. Five values of each one are included in `summary.txt`.
- In the electricity stream, repeating the last label is correct in 85.3% of the rows. This is more than any
  detector.

## How to run it

```bash
python timing/download.py      # data, not included in this repository
python timing/run.py weather   # one stream, less than a minute
python timing/run.py           # all the streams
python timing/calibration.py   # synthetic streams
python timing/summary.py
python timing/figures.py
pytest tests/test_timing.py
```

The complete experiment took approximately 15 hours in a laptop. More than a third of
the time corresponds to the random forest with the airline data.

## References

- Baier, L., Schlör, T., Schöffer, J. and Kühl, N. (2021). Detecting Concept Drift With Neural Network
  Model Uncertainty. [arXiv:2107.01873](https://arxiv.org/abs/2107.01873)
- Losing, V., Hammer, B. and Wersing, H. (2016). KNN Classifier with Self Adjusting Memory for
  Heterogeneous Concept Drift. ICDM. Source of the Rialto stream and of the weather files.
- Souza, V. et al. (2020). Challenges in Benchmarking Stream Learning Algorithms with Real-world Data.
  [arXiv:2005.00113](https://arxiv.org/abs/2005.00113)
- Winter, A. et al. (2023). An Empirical Study of Uncertainty Estimation Techniques for Detecting Drift
  in Data Streams. [arXiv:2311.13374](https://arxiv.org/abs/2311.13374)
