"""CPU light metering for a single unscaled linear render."""

import numpy as np


_TARGET_Y = 0.18
_TARGET_P99 = 0.98
_MIN_GAIN = 1.0 / 16.0
_MAX_GAIN = 16.0


def _highlight_p99(rgb: np.ndarray):
    peaks = rgb.max(axis=1)[np.isfinite(rgb).all(axis=1)]
    if not peaks.size:
        return None
    peaks = peaks.astype(np.float64, copy=False)
    # Interpolation can overflow when subtracting opposite-sign HDR extremes.
    with np.errstate(over="ignore"):
        p99 = float(np.percentile(peaks, 99))
    if not np.isfinite(p99):
        p99 = 2.0 * float(np.percentile(peaks * 0.5, 99))
    return p99


def meter_light(xyz: np.ndarray, linear_rgb: np.ndarray) -> dict:
    """Meter finite positive Y; invalid RGB samples only affect highlight metering."""
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or linear_rgb.shape != xyz.shape:
        raise ValueError("xyz and linear_rgb must have matching H×W×3 shapes")

    y = xyz[..., 1]
    foreground = np.isfinite(y) & (y > 0)
    if not foreground.any():
        return {
            "gain": 1.0,
            "measured_median_y": None,
            "p99": None,
            "limited_by": "no_foreground",
        }

    # The interpolated 50th percentile avoids summing two large middle values.
    median_y = float(np.percentile(y[foreground].astype(np.float64, copy=False), 50))
    p99 = _highlight_p99(linear_rgb[foreground])

    gain = _TARGET_Y / median_y
    limited_by = "median_y"
    if p99 is not None and p99 > 0:
        highlight_gain = _TARGET_P99 / p99
        if highlight_gain < gain:
            gain, limited_by = highlight_gain, "p99"
    if gain < _MIN_GAIN:
        gain, limited_by = _MIN_GAIN, "min_gain"
    elif gain > _MAX_GAIN:
        gain, limited_by = _MAX_GAIN, "max_gain"

    return {
        "gain": gain,
        "measured_median_y": median_y,
        "p99": p99,
        "limited_by": limited_by,
    }
