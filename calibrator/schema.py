"""Which PhotonVision pipeline settings the calibrator may write, and their exact Java types.

PhotonVision (v2026.3.4) applies settings by reflection. An `int` field cast from a float
(e.g. gain 50.0) fails with only a log line on the coprocessor, so we always coerce here.
Video mode / resolution is deliberately NOT writable (team decision).
"""

from __future__ import annotations

from typing import Any

# key -> python type matching the Java field
WRITABLE: dict[str, type] = {
    # camera
    "cameraAutoExposure": bool,
    "cameraExposureRaw": float,
    "cameraGain": int,
    "cameraBrightness": int,
    "cameraRedGain": int,
    "cameraBlueGain": int,
    "cameraAutoWhiteBalance": bool,
    "cameraWhiteBalanceTemp": float,
    # AprilTag pipeline
    "decimate": int,
    "blur": float,
    "threads": int,
    "decisionMargin": int,
    "numIterations": int,
    "refineEdges": bool,
}

# Settings that switch a camera's automatic mode. They are written LAST, because setting
# exposure on a USB camera forces auto-exposure off as a side effect.
AUTO_KEYS = ("cameraAutoExposure", "cameraAutoWhiteBalance")


def coerce(key: str, value: Any) -> Any:
    if key not in WRITABLE:
        raise KeyError(f"'{key}' is not a setting the calibrator is allowed to change")
    t = WRITABLE[key]
    if t is bool:
        return bool(value)
    if t is int:
        return int(round(float(value)))
    return float(value)


def ordered_batches(settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Split settings into [normal keys, auto-mode keys] so auto-mode is applied last."""
    normal = {k: coerce(k, v) for k, v in settings.items() if k not in AUTO_KEYS}
    auto = {k: coerce(k, v) for k, v in settings.items() if k in AUTO_KEYS}
    return [b for b in (normal, auto) if b]


def snapshot(pipeline_settings: dict[str, Any]) -> dict[str, Any]:
    """The writable subset of a camera's current pipeline settings."""
    return {k: pipeline_settings[k] for k in WRITABLE if k in pipeline_settings}
