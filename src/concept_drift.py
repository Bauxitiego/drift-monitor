"""Concept drift detection with ADWIN (Bifet and Gavaldà, 2007), using the `river` library.

The detector receives whether each prediction was correct. PSI and the KS test (drift.py)
only use the inputs, so they cannot detect a change in the relation between the inputs and
the label.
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
        """Add one labelled outcome. Returns True when a change is detected."""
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
