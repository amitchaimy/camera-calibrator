"""What each tunable setting's real range is for a given camera.

Facts below come from PhotonVision v2026.3.4 source:
  * Exposure: each camera reports minExposureRaw / maxExposureRaw. USB cameras get these from
    the V4L2 exposure control; Pi CSI (libcamera) cameras use microseconds. Not 0-100.
  * Gain: the UI shows 0-100, but on USB cameras PhotonVision writes the number straight to the
    V4L2 "gain" control, whose real range depends on the sensor. So the useful range is unknown
    until we probe it. On CSI cameras 0-100 is mapped to analog gain 1x-10x. -1 = not supported.
  * Brightness: 0-100; PhotonVision rescales it to the camera's own range.
  * Red/Blue AWB gain: 0-100, -1 = not supported.
  * White balance temp: minWhiteBalanceTemp / maxWhiteBalanceTemp from the camera.
  * AprilTag pipeline sliders: decimate 1-8, blur 0-5, threads 1-8, decision margin 0-250,
    pose iterations 0-500, refine edges on/off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SettingRange:
    key: str  # PhotonVision pipeline-setting key
    label: str
    current: Any
    min: float | None
    max: float | None
    step: float = 1
    scale: str = "linear"  # "log" for exposure
    supported: bool = True
    range_known: bool = True  # False -> must be probed on the real camera
    note: str = ""


def _num(v: Any, default: float | None = None) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def current_video_mode(cam: dict[str, Any]) -> dict[str, Any] | None:
    ps = cam.get("currentPipelineSettings") or {}
    idx = ps.get("cameraVideoModeIndex")
    modes = cam.get("videoFormatList") or {}
    mode = modes.get(idx) if idx is not None else None
    if mode is None and idx is not None:
        mode = modes.get(str(idx))
    return mode


def camera_ranges(cam: dict[str, Any]) -> list[SettingRange]:
    ps = cam.get("currentPipelineSettings") or {}
    csi = bool(cam.get("isCSICamera"))
    out: list[SettingRange] = []

    exp_min = _num(cam.get("minExposureRaw"), _num(ps.get("cameraMinExposureRaw")))
    exp_max = _num(cam.get("maxExposureRaw"), _num(ps.get("cameraMaxExposureRaw")))
    exp_note = "microseconds" if csi else "camera units (V4L2, often 100 us)"
    mode = current_video_mode(cam)
    if mode and mode.get("fps"):
        frame_us = 1e6 / float(mode["fps"])
        exp_note += f"; frame time at {mode['fps']} fps = {frame_us:.0f} us"
    out.append(
        SettingRange(
            "cameraExposureRaw", "Exposure", ps.get("cameraExposureRaw"),
            exp_min, exp_max, scale="log", note=exp_note,
        )
    )

    gain = ps.get("cameraGain", -1)
    gain_supported = _num(gain, -1) >= 0
    out.append(
        SettingRange(
            "cameraGain", "Gain", gain, 0, 100,
            supported=gain_supported,
            range_known=csi,
            note=(
                "UI 0-100 -> analog gain 1x-10x" if csi
                else "UI shows 0-100 but value goes raw to the sensor; real useful range will be probed"
            ) if gain_supported else "not supported by this camera",
        )
    )

    out.append(
        SettingRange("cameraBrightness", "Brightness", ps.get("cameraBrightness"), 0, 100,
                     note="percent of the camera's own range")
    )

    for key, label in (("cameraRedGain", "Red AWB gain"), ("cameraBlueGain", "Blue AWB gain")):
        v = ps.get(key, -1)
        sup = _num(v, -1) != -1
        out.append(SettingRange(key, label, v, 0, 100, supported=sup,
                                note="" if sup else "not supported by this camera"))

    wb_min, wb_max = _num(cam.get("minWhiteBalanceTemp")), _num(cam.get("maxWhiteBalanceTemp"))
    out.append(
        SettingRange(
            "cameraWhiteBalanceTemp", "White balance temp", ps.get("cameraWhiteBalanceTemp"),
            wb_min, wb_max,
            supported=wb_min is not None and wb_max is not None and wb_max > wb_min,
        )
    )
    return out


def apriltag_ranges(cam: dict[str, Any]) -> list[SettingRange]:
    ps = cam.get("currentPipelineSettings") or {}
    if "decimate" not in ps:  # not an AprilTag pipeline
        return []
    return [
        SettingRange("decimate", "Decimate", ps.get("decimate"), 1, 8,
                     note="higher = faster, less range"),
        SettingRange("blur", "Blur", ps.get("blur"), 0, 5, step=0.1),
        SettingRange("threads", "Threads", ps.get("threads"), 1, 8,
                     note="match to free CPU cores"),
        SettingRange("decisionMargin", "Decision margin cutoff", ps.get("decisionMargin"), 0, 250),
        SettingRange("numIterations", "Pose iterations", ps.get("numIterations"), 0, 500),
        SettingRange("refineEdges", "Refine edges", ps.get("refineEdges"), 0, 1, note="on/off"),
    ]
