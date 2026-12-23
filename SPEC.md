# Drift monitor: design

## Purpose

This project builds a pipeline that serves a model, detects changes in the data, retrains the model when a change
is detected, and replaces it only if the new version is better. The purpose is to find out whether retraining after
a detected change gives better results than two simpler policies: never retraining, and retraining on a fixed
schedule.

## Previous work

The methods are not new. The Population Stability Index (PSI) and the Kolmogorov-Smirnov (KS) test are standard, and
ADWIN was proposed by Bifet and Gavaldà (2007). ADWIN is used through the `river` library. The work done here is the
complete pipeline and the comparison of the three policies on real data.

## Data

The dataset is `electricity` (ELEC2), number 151 in OpenML. It has 45,312 records taken every half hour in the
electricity market of New South Wales, Australia, between May 1996 and December 1998 (Harries, 1999). The label says
whether the price will go up or down compared with a moving average. The classes have 57.5% and 42.5% of the records.

During this period the market was extended to include neighbouring regions. The changes in the data therefore have a
known cause and were not generated artificially.

## Method

1. The data is divided in chronological order. The first part is used for training and the rest is treated as a live
   stream. With a random division, the changes over time would not be visible.
2. A FastAPI application receives the features, returns the prediction and records every request.
3. Two types of drift are measured. For data drift, PSI and the KS test compare the recent values of each feature with
   the training data. A PSI above 0.2 is marked as a change and a PSI above 0.25 requires action, which are commonly
   used limits. For concept drift, ADWIN follows the accuracy of the model. PSI only uses the inputs, so it cannot
   detect a change in the relation between the inputs and the label.
4. When a detector gives a signal, a new model is trained with the most recent labelled data. It replaces the current
   model only if it has a better accuracy on recent data that was not used for training.
5. The three policies are applied to the same stream and evaluated with the same blocks of data.

## Checks

| Check | Result |
|---|---|
| The accuracy of a fixed model changes over time | [`notes/01-confirm-drift.md`](notes/01-confirm-drift.md) |
| Every request is recorded and has the correct label | [`notes/02-serving-layer.md`](notes/02-serving-layer.md) |
| PSI and KS separate equal and different distributions | [`notes/03-data-drift-detector.md`](notes/03-data-drift-detector.md) |
| ADWIN detects a known change and is stable without one | [`notes/04-concept-drift-detector.md`](notes/04-concept-drift-detector.md) |
| The evaluation step rejects new models that are worse | [`notes/05-results.md`](notes/05-results.md) |
