"""Send requests from the stream through the FastAPI application and verify three things:

1. Every request is recorded.
2. The recorded predictions are equal to the ones obtained by calling the model directly.
3. Each label is added to the correct request_id.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fastapi.testclient import TestClient

from data import FEATURES, chronological_split, load
import serving

N_REQUESTS = 200


def main():
    serving.LOG_PATH.unlink(missing_ok=True)
    serving.load_model()
    client = TestClient(serving.app)

    assert client.get("/health").json()["model_loaded"] is True

    df = load()
    _, stream = chronological_split(df, train_frac=0.2)
    batch = stream.iloc[:N_REQUESTS]

    request_ids = []
    direct_model_preds = serving._state["model"].predict(batch[FEATURES])
    for i, (_, row) in enumerate(batch.iterrows()):
        payload = {f: float(row[f]) for f in FEATURES}
        r = client.post("/predict", json=payload)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["prediction"] == int(direct_model_preds[i]), \
            f"served prediction disagrees with direct model call at row {i}"
        request_ids.append(body["request_id"])

    # Label every second request, so the log has rows with and without a label.
    labelled = {}
    for i, rid in enumerate(request_ids):
        if i % 2 == 0:
            true_label = int(batch.iloc[i]["label"])
            client.post("/label", json={"request_id": rid, "true_label": true_label})
            labelled[rid] = true_label

    lines = [json.loads(line) for line in open(serving.LOG_PATH)]
    predict_records = [r for r in lines if "prediction" in r]
    label_records = [r for r in lines if "label_for" in r]

    assert len(predict_records) == N_REQUESTS, \
        f"expected {N_REQUESTS} predict records, found {len(predict_records)}"
    assert len(label_records) == len(labelled), \
        f"expected {len(labelled)} label records, found {len(label_records)}"
    assert {r["request_id"] for r in predict_records} == set(request_ids), \
        "predict records do not match the issued request_ids"
    for r in label_records:
        assert r["true_label"] == labelled[r["label_for"]], \
            f"label mismatch for {r['label_for']}"

    print(f"{N_REQUESTS} requests sent, {len(predict_records)} predict records logged")
    print(f"{len(labelled)} labels submitted, {len(label_records)} label records logged")
    print("all served predictions match direct model inference")
    print("all labels attached to the correct request_id")
    print("all checks passed")


if __name__ == "__main__":
    main()
