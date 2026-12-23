"""Serving application.

The label of a request is known some time after the prediction, so there are two endpoints.
`/predict` records the request and returns the prediction, and `/label` adds the outcome
later. The accuracy can only be calculated with the requests that have a label.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from data import FEATURES

LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "serving_log.jsonl"
MODEL_PATH = Path(__file__).resolve().parent.parent / "checkpoints" / "current_model.joblib"

app = FastAPI(title="drift-monitor serving")
_log_lock = Lock()
_state: dict = {"model": None, "model_version": None}


class PredictRequest(BaseModel):
    nswprice: float
    nswdemand: float
    vicprice: float
    vicdemand: float
    transfer: float


class PredictResponse(BaseModel):
    request_id: str
    prediction: int
    model_version: str


class LabelRequest(BaseModel):
    request_id: str
    true_label: int


def load_model(path: Path = MODEL_PATH) -> None:
    _state["model"] = joblib.load(path)
    _state["model_version"] = path.stat().st_mtime_ns
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def _append_log(record: dict) -> None:
    with _log_lock, open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


@app.on_event("startup")
def _startup() -> None:
    if MODEL_PATH.exists() and _state["model"] is None:
        load_model()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _state["model"] is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if _state["model"] is None:
        raise HTTPException(503, "no model loaded")

    x = pd.DataFrame([{f: getattr(req, f) for f in FEATURES}])
    pred = int(_state["model"].predict(x)[0])
    request_id = str(uuid.uuid4())

    _append_log({
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "features": req.model_dump(),
        "prediction": pred,
        "model_version": str(_state["model_version"]),
        "true_label": None,
    })
    return PredictResponse(request_id=request_id, prediction=pred,
                            model_version=str(_state["model_version"]))


@app.post("/label")
def submit_label(req: LabelRequest) -> dict:
    """Add the outcome of a request. It is written as a new record and the original line is
    not modified, which avoids conflicts with predictions made at the same time.
    """
    _append_log({
        "request_id": req.request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "label_for": req.request_id,
        "true_label": req.true_label,
    })
    return {"status": "recorded"}
