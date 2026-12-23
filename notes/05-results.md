# Comparison of the three policies

20 August 2026

The three policies were applied to the same stream, in blocks of 500 rows and with the same evaluation. The comparison
can be repeated with `scripts/05_run_comparison.py`.

## Results

| Policy | Accuracy | Retrain attempts | Accepted | Rejected |
|---|---|---|---|---|
| Never retrained | 0.7079 | 0 | n/a | n/a |
| Fixed schedule (every 4 blocks) | 0.6627 | 18 | 9 | 9 |
| Drift detected | 0.6667 | 36 | 17 | 19 |

The model without retraining has the highest accuracy. Retraining after a detected change is only slightly better than
the fixed schedule.

The next table divides the stream in three parts.

| Part | Never retrained | Fixed schedule | Drift detected |
|---|---|---|---|
| First third | 0.7239 | 0.7239 | 0.7171 |
| Middle third | 0.6418 | 0.6413 | 0.6492 |
| Last third | 0.7582 | 0.6230 | 0.6338 |

In the middle part, where the accuracy decreases, the three policies have similar values. The difference appears in the
last part. There the fixed model improves, and the two policies with retraining have a lower accuracy than in the middle
part.

## Correction

23 December 2026

Two facts were missing in this note. First, repeating the last label is correct in 85.8% of the same rows, more than the
three policies. Second, the policy with drift detection retrained at every opportunity: 36 times in 72 blocks, with a
minimum interval of two blocks. It was equivalent to a fixed schedule with a shorter interval. The results therefore do
not show whether the detectors select adequate moments. This is studied in [`timing/`](../timing/).

## Discussion

During the middle part, both policies trained new models with recent data. These models learned a relation between the
features and the price that was temporary. When the market became similar to its initial state, the original model was
adequate again and the new ones were not.

The evaluation step rejected 9 of 18 models with the fixed schedule and 19 of 36 with drift detection. However, it did
not prevent the problem. The step compares both models on recent data, and it has no information about the data that comes
later. A new model can be better on the recent rows and worse on the following ones.

The detectors identified real changes in the data. The results indicate that retraining automatically after each one is
not adequate when the change is temporary. For this type of data, the signal could be used to ask for a review of the
model.

## Limitations

Only one dataset and one type of model were used. With a permanent change, retraining could give a better result than the
fixed model. This case was not tested.
