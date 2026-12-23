"""Pipeline for the three policies: static, periodic and drift-triggered. They use the same
code and only differ in the condition for retraining.

A new model is trained with the first 80% of a recent window. It replaces the current model
only if it is better on the last 20% of the same window. No data after the current position
of the stream is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from data import FEATURES
from drift import check_features
from concept_drift import ConceptDriftMonitor

Policy = Literal["static", "periodic", "drift_triggered"]


@dataclass
class RetrainAttempt:
    chunk_index: int
    candidate_acc: float
    current_acc: float
    promoted: bool


@dataclass
class Pipeline:
    policy: Policy
    initial_model: object
    train_baseline: pd.DataFrame
    train_window: int = 4000
    periodic_every_chunks: int = 4
    min_chunks_between_retrains: int = 2

    model: object = None
    chunks_since_retrain: int = 0
    drift_monitor: ConceptDriftMonitor = field(default_factory=ConceptDriftMonitor)
    retrain_log: list[RetrainAttempt] = field(default_factory=list)
    chunk_accuracies: list[float] = field(default_factory=list)
    accuracy_denominator: int = 0
    accuracy_correct: int = 0

    def __post_init__(self):
        self.model = self.initial_model
        self._baseline = self.train_baseline

    def score_chunk(self, chunk: pd.DataFrame) -> np.ndarray:
        preds = self.model.predict(chunk[FEATURES])
        correct = preds == chunk["label"].to_numpy()
        self.chunk_accuracies.append(float(correct.mean()))
        self.accuracy_correct += int(correct.sum())
        self.accuracy_denominator += len(correct)
        return correct

    def observe_and_maybe_retrain(self, chunk_index: int, chunk: pd.DataFrame,
                                   correct: np.ndarray, recent_history: pd.DataFrame) -> None:
        self.chunks_since_retrain += 1

        drift_signal = False
        if self.policy == "drift_triggered":
            for c in correct:
                self.drift_monitor.update(bool(c))
            feature_drift = check_features(self._baseline, chunk, FEATURES)
            data_drift_flagged = any(v["drift_flag"] for v in feature_drift.values())
            concept_drift_flagged = len(self.drift_monitor.drift_points) > 0 and \
                self.drift_monitor.drift_points[-1] > self.drift_monitor.n_seen - len(correct)
            drift_signal = data_drift_flagged or concept_drift_flagged

        should_retrain = {
            "static": False,
            "periodic": self.chunks_since_retrain >= self.periodic_every_chunks,
            "drift_triggered": drift_signal and self.chunks_since_retrain >= self.min_chunks_between_retrains,
        }[self.policy]

        if not should_retrain:
            return

        window = recent_history.tail(self.train_window)
        if len(window) < 500:
            return

        split = int(len(window) * 0.8)
        train_part, holdout_part = window.iloc[:split], window.iloc[split:]

        candidate = LogisticRegression(max_iter=1000)
        candidate.fit(train_part[FEATURES], train_part["label"])

        candidate_acc = accuracy_score(holdout_part["label"], candidate.predict(holdout_part[FEATURES]))
        current_acc = accuracy_score(holdout_part["label"], self.model.predict(holdout_part[FEATURES]))
        promoted = candidate_acc >= current_acc

        self.retrain_log.append(RetrainAttempt(chunk_index, candidate_acc, current_acc, promoted))
        self.chunks_since_retrain = 0

        if promoted:
            self.model = candidate
            self._baseline = train_part

    @property
    def overall_accuracy(self) -> float:
        return self.accuracy_correct / max(self.accuracy_denominator, 1)
