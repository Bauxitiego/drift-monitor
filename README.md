# drift-monitor

The accuracy of a model can change after it is deployed, because the data changes. This project
implements a pipeline that serves a model with FastAPI, detects changes in the data, retrains the
model and replaces it only when the new one is more accurate on recent data. The pipeline was then
used to compare three policies: never retraining, retraining on a fixed schedule, and retraining
when drift is detected.

A second experiment, in [`timing/`](timing/), studies whether drift detectors select better moments
for retraining than random ones.

## Results

The data is [ELEC2](https://www.openml.org/search?type=data&id=151) (Harries, 1999), 45,312
half-hourly records of the electricity market in New South Wales. The first 20% of the records
were used to train the initial model and the rest were processed in time order.

| Policy | Accuracy | Retraining attempts | Models replaced |
|---|---|---|---|
| Never retrained | 0.7079 | 0 | 0 |
| Fixed schedule | 0.6627 | 18 | 9 |
| Drift detected | 0.6667 | 36 | 17 |

The model that was never retrained had the highest accuracy of the three. However, repeating the last
label is correct in 85.8% of the same records. The accuracy of the three policies is therefore low for
this dataset, where consecutive labels are frequently equal.

The policy with drift detection retrained 36 times, which is the maximum number allowed by its minimum
interval of two blocks. Drift was detected at every opportunity. For this reason, the comparison
does not evaluate whether the detectors select adequate moments. In practice, it compares two
fixed schedules with different intervals. The experiment in [`timing/`](timing/) was made to answer that
question.

In order to study the difference between the policies, the stream was divided into three parts:

| Part of the stream | Never retrained | Fixed schedule | Drift detected |
|---|---|---|---|
| First third | 0.7239 | 0.7239 | 0.7171 |
| Middle third | 0.6418 | 0.6413 | 0.6492 |
| Last third | 0.7582 | 0.6230 | 0.6338 |

In the middle third the accuracy of the three policies drops to a similar value. In the last third
the market returns partially to its earlier behaviour. The retrained models had been fitted to the
middle period, and their accuracy decreased further. The original model recovered.

## Method

Two types of change are measured. The Population Stability Index (PSI) and the Kolmogorov-Smirnov
test compare the distribution of the inputs with the training data. ADWIN (Bifet and Gavaldà, 2007),
from the `river` library, follows the accuracy of the predictions. When retraining starts, a new
model is trained with the first 80% of the latest 4,000 records and compared with the current one
on the remaining 20%.

Two errors were found and corrected while testing with ELEC2. Three of the features are constant in
the training period, and the first implementation of PSI returned 0 for them, the value that means
no drift. It now returns an undefined value and the Kolmogorov-Smirnov test is used. Also, the
reset of the ADWIN monitor did not clear its sample counter.

The work done at each step is described in [`notes/`](notes/), and the design in
[`SPEC.md`](SPEC.md).

## Limitations

The comparison was made with one dataset, one type of model and one window size. In a dataset where
the change is permanent, retraining could give a better result than the one reported here.

## How to run it

```bash
python3.12 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

./.venv/bin/python scripts/01_confirm_drift.py     # accuracy over time in ELEC2
./.venv/bin/python scripts/train_initial_model.py  # train the initial model
./.venv/bin/python scripts/02_verify_serving.py    # test the API
./.venv/bin/pytest tests/                           # drift detector tests
./.venv/bin/python scripts/05_run_comparison.py     # compare the three policies
```

## License

Apache 2.0. The ELEC2 dataset is downloaded with the `openml` package and is not included in this
repository.
