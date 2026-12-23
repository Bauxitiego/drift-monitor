# Serving and logging

20 August 2026

The application (`src/serving.py`) has two endpoints. `/predict` records the request and returns the prediction.
`/label` adds the real outcome later. They are separate because the outcome is not known at the time of the prediction:
the change of the price can only be observed afterwards. As a consequence, the concept drift detector can only use the
requests that already have a label.

## Test

In order to test the application, 200 requests were taken from the stream in chronological order and sent through the
FastAPI `TestClient`. A label was added to every second request.

- The 200 requests were recorded.
- All the predictions were equal to the ones obtained by calling the model directly.
- The 100 labels were added to the correct `request_id`.

## Error corrected

The model was trained with a DataFrame that has column names, but the application sent the features as an array without
names. `scikit-learn` accepts this and gives a warning in each call. The application now sends a DataFrame with the
names of the columns, so a different order of the features cannot produce a wrong prediction.
