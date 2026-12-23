# Plan of the timing experiment

23 December 2026. This plan was written before running the experiment.

## Question

A drift detector decides when a model is retrained. If the model is retrained the same number of
times at random moments, is the accuracy lower?

## Data

Nine streams in time order from five sources: electricity prices (ELEC2), weather in Nebraska,
airline delays, images of the Rialto bridge, and five streams of the insect sensors of Souza et al.
(2020). The five insect streams come from the same experiment, so they are not independent.

Two synthetic streams are used to verify the method. One has no change, and the other has four
abrupt changes at known positions.

## Method

The stream is divided into blocks of 100 rows (500 for the airline data). A model is trained at the
end of every block with the last 1,000 rows, and its predictions are recorded for the rest of the
stream. With this table, the accuracy of any retraining schedule can be calculated without training
again. The labels are assumed to be available immediately, which favours the detectors.

Two models are used, a logistic regression and a random forest of 50 trees.

Nine detectors are evaluated. ADWIN, DDM, EDDM, FHDDM, HDDM-A, HDDM-W and Page-Hinkley use the errors
of the current model. The Kolmogorov-Smirnov test and the PSI compare the last 500 rows of each feature with
the training data of the current model. An alarm retrains the model at the end of the block and
restarts the detector. An alarm caused by a decrease of the error is ignored.

## Controls

1. Random timing: the same number of retrainings k at random blocks, 9,999 times.
2. Shifted timing: the moments of the detector, moved in a circle along the stream. This keeps the
   distances between them.
3. Fixed schedule with k retrainings, for 50 starting points.
4. Best possible schedule with k retrainings, calculated afterwards with dynamic programming.
5. Never retraining, retraining at every block, the most frequent class and repeating the last label.

## Measures

The main measure is the timing score: (detector - mean of random) / (best possible - mean of random).
It is 0 for random timing and 1 for the best possible schedule.

A one-sided p-value is the proportion of random schedules with at least the accuracy of the detector.
In each stream and model, it is corrected with the Holm method for the nine detectors. A corrected
value below 0.05 is considered evidence that the timing is better than random.

The main analysis uses the default parameters of each detector. Settings with fewer than 3
retrainings, or where more than half of the blocks have one, are reported but not included in the
summary, because the timing has little or no freedom there.

## Additional analyses

- Five values of the main parameter of each detector.
- Training windows of 500 and 2,000 rows.
- Waiting 500 or 1,000 rows after the alarm before training, since the window at the moment of the
  alarm contains rows from before the change.
- Three seeds of the random forest.

## What would change the conclusion

If the detectors do not have a high timing score in the synthetic stream with changes, the
implementation is not adequate and the results on the other streams are not valid. If the timing score is close to
zero in most streams, the detectors do not select better moments than random. If it is clearly above
zero but lower than the one of a fixed schedule, the detectors are useful only when the number of
retrainings is not known in advance.

## Changes made before looking at the real streams

23 December 2026, after the results of the two synthetic streams.

- In the synthetic stream with changes, most detectors found the changes, but retraining at the moment of the alarm
  had a timing score near zero. At that moment, the last 1,000 rows are mostly from before the change.
  With a wait of 1,000 rows the score was approximately 0.9 for the detectors based on the error. The
  condition of the plan is therefore met only with the wait. For this reason, both versions are now
  main analyses, with the same importance: retraining at the alarm, and retraining after waiting for
  one full window.
- With a wait, two retrainings cannot be closer than the wait. The random schedules now have the same
  minimum distance.
- The method is also applied to 100 synthetic streams without changes and 100 with changes, in order
  to verify the proportion of false positives.
- The literature review found that the comparison with random timing is not new. Baier et al. (2021)
  used it as a baseline, and Winter et al. (2023) in an appendix. This experiment is a replication and
  extension with standard detectors, a full distribution of random schedules and the best possible schedule.

## Changes made after the review of the method

23 December 2026. An automated review of the code included a second implementation for two streams, with the
same retraining moments and accuracies in the 12 cases compared. The review had access to some
results of the weather, electricity and insect streams, so the following changes are not blind.

- KS and PSI need 500 new rows after each training, so they cannot retrain at every block. The random
  and best possible schedules now have the minimum distance of each detector.
- A detector that retrains at almost every opportunity has no choice of the moment. The limit of the
  summary is now half of the maximum number of retrainings that the detector can have, instead of half
  of the blocks.
- The alarms of some detectors are grouped, and random schedules are then not an adequate reference.
  In streams without changes, DDM had 17% of p-values below 0.05. Evidence of better timing now
  requires a corrected p-value below 0.05 with the random schedules and a p-value below 0.05 with the shifted ones.
- The wait is also evaluated with windows of 500 and 2,000 rows, with a wait equal to the window.
- The width of the random interval is given in units of the timing score, because a result that is not
  significant may only mean that the stream is too short.
- The results are given for each source and for the two types of detector, based on the error and on
  the inputs.
