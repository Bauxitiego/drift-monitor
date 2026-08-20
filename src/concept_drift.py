"""Concept-drift detection via ADWIN (Bifet & Gavaldà, 2007), through `river` rather than
reimplemented - adaptive windowing with statistical change-point detection is a real
algorithmic subtlety worth trusting to a maintained streaming-ML library, the same reasoning
[[uplift-modeling]] used for econml's CausalForest rather than hand-rolling it.

This watches the model's live *correctness*, not its inputs - PSI and KS (data.py's
detectors) can only ever see whether the input distribution moved, never whether the
input-output relationship itself changed. A market restructuring that leaves feature
distributions looking similar but breaks what those features used to predict is exactly the
case PSI/KS would miss and this catches.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from river import drift


@dataclass
class ConceptDriftMonitor:
    detector: drift.ADWIN = field(default_factory=drift.ADWIN)
    n_seen: int = 0
    drift_points: list[int] = field(default_factory=list)

    def update(self, correct: bool) -> bool:
        """Feed one labelled outcome (was the prediction right). Returns True the instant
        a drift is detected, so a caller can react immediately rather than polling."""
        self.detector.update(int(correct))
        self.n_seen += 1
        if self.detector.drift_detected:
            self.drift_points.append(self.n_seen)
            return True
        return False

    def reset(self) -> None:
        self.detector = drift.ADWIN()
        self.drift_points = []
        self.n_seen = 0
