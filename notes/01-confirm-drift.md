# Accuracy of a fixed model over time

20 August 2026

Before building the detectors, it was necessary to confirm that the data changes enough to affect a model. A logistic
regression was trained with the first 20% of ELEC2 in chronological order (9,062 rows). The same model was then
evaluated on the other 36,250 rows, in windows of 2,000 rows.

## Results

The accuracy of the 18 windows is between 0.5695 and 0.8280, with a standard deviation of 0.0748. It does not decrease
continuously. In the first two windows it is about 0.78. Between rows 10,000 and 24,000 it is lower, mostly between
0.57 and 0.71. From row 26,000 to row 34,000 it increases again to values between 0.76 and 0.83.

The mean accuracy is 0.7369 in the first quarter of the stream and 0.7858 in the last one. Comparing only these two
values would suggest that there is no problem, because the decrease happens in the middle.

The change is therefore temporary. The relation between the features and the price moves away from the training data for
about 14,000 rows and then becomes similar to it again. A detector that only looks for a continuous decrease would not
be adequate for this data. The results of the project are also given for each part of the stream, because a single mean
would not show this behaviour.
