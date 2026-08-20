"""The serving layer standing in for a real production system.

Two endpoints, not one, because real deployments don't get the true label at prediction
time - it arrives later (a price either does or doesn't move up relative to a moving
average, and that's only known after the fact). `/predict` logs the request and returns a
prediction immediately; `/label` attaches the true outcome once it's known. Splitting these
is what makes the later accuracy-based concept-drift detector (Gate 3) honest: it can only
ever compute accuracy on requests that have actually been labelled, the same constraint a
real system has.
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
    """Simulated delayed feedback. Appends a new record rather than mutating the original
    log line - the log is append-only end to end, matching how real event logs work and
    keeping the write path simple (no seek-and-rewrite race with concurrent predictions)."""
    _append_log({
        "request_id": req.request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "label_for": req.request_id,
        "true_label": req.true_label,
    })
    return {"status": "recorded"}
