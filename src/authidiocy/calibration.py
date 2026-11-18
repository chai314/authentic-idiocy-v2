"""Thresholds from real images only (a size-alpha test).

The threshold is the (1 - fpr) quantile of oriented detector scores on the `calib` reals, so
about `fpr` of real photos get flagged by design. No fake image is used to set it.

`orientation` (+1/-1) says which direction of the raw score means "AI". It is fixed BEFORE the
test set is looked at: either from the method's stated direction or from the `dev` set, and
`orientation_source` records which. Never from `test`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Calibration:
    detector: str
    config: dict
    scores: list[float]  # raw scores on real calibration images
    fpr: float = 0.05
    orientation: int = 1
    orientation_source: str = "method"
    source: str = ""
    notes: dict = field(default_factory=dict)

    @property
    def oriented(self) -> np.ndarray:
        return self.orientation * np.asarray(self.scores, dtype=float)

    @property
    def threshold(self) -> float:
        """Threshold on the *oriented* score (NaN when there are no calibration reals)."""
        if len(self.scores) == 0:
            return float("nan")
        return float(np.quantile(self.oriented, 1 - self.fpr))

    def percentile(self, raw_score: float) -> float:
        """% of real calibration photos that look less AI-like than this image."""
        return float((self.oriented < self.orientation * raw_score).mean() * 100.0)

    def flagged(self, raw_score: float) -> bool:
        return self.orientation * raw_score > self.threshold

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        return cls(**json.loads(Path(path).read_text()))
