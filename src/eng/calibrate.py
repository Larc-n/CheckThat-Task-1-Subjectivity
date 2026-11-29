"""Decision-threshold calibration."""

from __future__ import annotations

from typing import Any

import numpy as np

from .metrics import sweep_threshold


def calibrate_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    calibration_cfg = cfg["calibrate"]
    return sweep_threshold(
        probs=probs,
        y_true=labels,
        start=float(calibration_cfg["grid_start"]),
        end=float(calibration_cfg["grid_end"]),
        step=float(calibration_cfg["grid_step"]),
    )
