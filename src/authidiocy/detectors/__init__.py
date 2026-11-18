from dataclasses import dataclass, field

import numpy as np


@dataclass
class DetectorOutput:
    """score: shape (B,), raw detector score. extras: per-image arrays, e.g. per-perturbation
    terms of shape (B, s, k). Orientation (which direction means 'AI') is fixed by calibration."""

    score: np.ndarray
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    seconds: float = 0.0
