# Serving and logging layer

20 Aug 2026.

FastAPI app (`src/serving.py`) with two endpoints, not one: `/predict` logs the request and
returns a prediction immediately, `/label` attaches the true outcome once it's known
separately. Splitting these matters because real deployments don't get the true label at
prediction time — a price either does or doesn't move up relative to a moving average, and
that's only known after the fact. Keeping them separate is what makes the later accuracy-
based concept-drift detector honest: it can only ever compute accuracy on requests that have
actually been labelled, the same constraint a real system has.

## Verified end to end, not assumed

Ran 200 real requests from the chronological stream through the actual app (`TestClient`,
exercising the real ASGI code path, not a mock), labelled every other one:

- 200/200 requests logged, none dropped.
- Every served prediction matches what the model returns when called directly — the
  serving path isn't corrupting or misrouting anything.
- 100/100 labels attached to the correct `request_id`, not just logged somewhere.

Found one small real issue in passing: predictions were sent to the model as an unnamed
numpy array while the model was trained on a named DataFrame, which sklearn accepts but
warns about on every single call. Fixed by passing a properly-named single-row DataFrame
instead — silences the warning and removes a real (if minor) risk of column-order bugs if
the feature list ever changes order.
