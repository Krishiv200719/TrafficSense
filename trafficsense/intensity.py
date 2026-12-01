"""Traffic-intensity classes derived from traffic volume.

Thresholds are the 1/3 and 2/3 quantiles of the *training* volumes only, so
the test period never influences where the class boundaries sit.

    Low     volume <  lower
    Medium  lower <= volume < upper
    High    volume >= upper
"""
from dataclasses import asdict, dataclass

import numpy as np

INTENSITY_LABELS = ("Low", "Medium", "High")


@dataclass(frozen=True)
class IntensityThresholds:
    lower: float
    upper: float

    def __post_init__(self):
        if not self.lower < self.upper:
            raise ValueError(f"lower ({self.lower}) must be below upper ({self.upper})")

    def to_dict(self) -> dict:
        return asdict(self)


def derive_thresholds(train_volume, quantiles=(1 / 3, 2 / 3)) -> IntensityThresholds:
    v = np.asarray(train_volume, dtype=float)
    if v.size == 0 or np.isnan(v).any():
        raise ValueError("training volumes must be non-empty and free of NaN")
    lower, upper = np.quantile(v, quantiles)
    return IntensityThresholds(float(lower), float(upper))


def to_intensity(volume, thresholds: IntensityThresholds) -> np.ndarray:
    v = np.asarray(volume, dtype=float)
    if np.isnan(v).any():
        raise ValueError("cannot classify NaN volumes")
    idx = np.digitize(v, [thresholds.lower, thresholds.upper], right=False)
    return np.array(INTENSITY_LABELS, dtype=object)[idx]
