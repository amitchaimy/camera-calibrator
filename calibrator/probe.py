"""Find the range where a setting actually changes the image.

Why: on USB cameras PhotonVision's gain (0-100 in the UI) is written raw to the sensor, whose
real gain range is sensor-specific. Typical result: values below ~16 do nothing (sensor minimum)
or everything above some value is identical. Searching the dead zone wastes calibration time.

Method: lock auto-exposure off, pick an exposure that puts the image mid-gray, step the setting
across 0-100 and measure average image brightness from the raw MJPEG stream. The effective range
is where the brightness keeps changing by more than measurement noise.
Point the camera at a STATIC, evenly lit scene while probing.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .errors import CalibrationError
from .pv_client import PhotonVisionClient
from .safety import SettingsGuard, find_camera
from .stream import FrameStats, measure_image

RESULTS_DIR = Path("results")

PROBE_POINTS: dict[str, list[int]] = {
    "cameraGain": [0, 2, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100],
    "cameraBrightness": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
}
ALIASES = {"gain": "cameraGain", "brightness": "cameraBrightness"}

Measure = Callable[[], Awaitable[FrameStats]]


@dataclass
class ProbePoint:
    value: float
    mean: float
    noise: float
    clipped_high_pct: float
    clipped_low_pct: float


@dataclass
class ProbeResult:
    key: str
    exposure_used: float | None
    points: list[ProbePoint] = field(default_factory=list)
    responds: bool = False
    effective_min: float | None = None
    effective_max: float | None = None
    saturated: bool = False
    notes: list[str] = field(default_factory=list)


def effective_range(points: list[ProbePoint], min_threshold: float = 2.0) -> tuple[bool, float | None, float | None]:
    """(responds, lo, hi): lo = last value of the flat start, hi = first value of the flat end."""
    if len(points) < 2:
        return False, None, None
    noise = max(p.noise for p in points)
    thr = max(min_threshold, 3.0 * noise)
    first, last = points[0].mean, points[-1].mean
    if abs(last - first) < thr:
        return False, None, None
    lo = points[0].value
    for p in points:
        if abs(p.mean - first) <= thr:
            lo = p.value
        else:
            break
    hi = points[-1].value
    for p in reversed(points):
        if abs(last - p.mean) <= thr:
            hi = p.value
        else:
            break
    return True, lo, hi


async def _measure_point(guard: SettingsGuard, measure: Measure, key: str, value: float,
                         settle_s: float) -> ProbePoint:
    await guard.apply(**{key: value})
    await asyncio.sleep(settle_s)
    st = await measure()
    return ProbePoint(value, st.mean, st.mean_std, st.clipped_high_pct, st.clipped_low_pct)


async def find_exposure_for_mean(guard: SettingsGuard, measure: Measure, exp_min: float, exp_max: float,
                                 target: float, settle_s: float, steps: int = 7) -> tuple[float, float]:
    """Log-scale bisection on exposure to reach roughly `target` mean gray. Returns (exposure, mean)."""
    lo, hi = math.log(max(exp_min, 1e-3)), math.log(max(exp_max, exp_min + 1))
    best = (math.exp(hi), -1.0)
    for _ in range(steps):
        mid = (lo + hi) / 2
        exp = math.exp(mid)
        p = await _measure_point(guard, measure, "cameraExposureRaw", exp, settle_s)
        if abs(p.mean - target) < abs(best[1] - target):
            best = (exp, p.mean)
        if abs(p.mean - target) < 8:
            break
        if p.mean < target:
            lo = mid
        else:
            hi = mid
    return best


async def probe_setting(guard: SettingsGuard, measure: Measure, cam: dict[str, Any], key: str,
                        settle_s: float = 0.6, log=print) -> ProbeResult:
    ps = cam.get("currentPipelineSettings") or {}
    if float(ps.get(key, -1)) < 0 and key in ("cameraGain",):
        r = ProbeResult(key, None)
        r.notes.append("not supported by this camera")
        return r

    exp_min = float(cam.get("minExposureRaw") or ps.get("cameraMinExposureRaw") or 1)
    exp_max = float(cam.get("maxExposureRaw") or ps.get("cameraMaxExposureRaw") or 100)
    # mid-point for the swept setting, then an exposure that gives mid-dark gray
    await guard.apply(**{key: 50})
    target = 50.0 if key == "cameraGain" else 100.0
    exposure, got = await find_exposure_for_mean(guard, measure, exp_min, exp_max, target, settle_s)
    result = ProbeResult(key, exposure)
    log(f"  {key}: using exposure {exposure:.4g} (mean gray {got:.0f})")
    if got < 15:
        result.notes.append("scene is very dark even at max exposure; add light or remove lens cap")

    for v in PROBE_POINTS[key]:
        p = await _measure_point(guard, measure, key, v, settle_s)
        result.points.append(p)
        log(f"    {key}={v:<4g} mean {p.mean:6.1f}  noise {p.noise:4.1f}  clipped {p.clipped_high_pct:4.1f}%")

    # drift check: repeat the 50 point, compare to the sweep
    again = await _measure_point(guard, measure, key, 50, settle_s)
    ref = next(p for p in result.points if p.value == 50)
    if abs(again.mean - ref.mean) > max(4.0, 4 * max(again.noise, ref.noise)):
        result.notes.append(f"image changed during probe ({ref.mean:.0f} -> {again.mean:.0f}); "
                            "lighting/scene not static, rerun")

    result.responds, result.effective_min, result.effective_max = effective_range(result.points)
    result.saturated = result.points[-1].clipped_high_pct > 50 or result.points[0].clipped_low_pct > 50
    if result.saturated:
        result.notes.append("image clipped at an end of the sweep; that end of the range is a lower bound")
    if not result.responds:
        result.notes.append("changing this setting did not change the image")
    return result


async def run_probe(host: str, port: int, camera: str | None, keys: list[str], settle_s: float,
                    log=print) -> int:
    keys = [ALIASES.get(k, k) for k in keys]
    for k in keys:
        if k not in PROBE_POINTS:
            raise CalibrationError(f"cannot probe '{k}'; choose from {', '.join(ALIASES)}")
    client = PhotonVisionClient(host, port)
    await client.connect()
    try:
        cam = find_camera(client, camera)
        stream_port = cam.get("inputStreamPort")
        if not stream_port:
            raise CalibrationError("camera has no input stream port (disconnected?)")

        async def measure() -> FrameStats:
            return await measure_image(host, int(stream_port))

        results: list[ProbeResult] = []
        async with SettingsGuard(client, cam, log=log) as guard:
            ps = cam.get("currentPipelineSettings") or {}
            if ps.get("cameraAutoExposure"):
                await guard.apply(cameraAutoExposure=False)
                # some Arducam sensors make PhotonVision toggle AE with 2x2 s sleeps
                await asyncio.sleep(5)
            for k in keys:
                log(f"Probing {k} on '{cam.get('nickname')}' ...")
                results.append(await probe_setting(guard, measure, cam, k, settle_s, log))

        out = {
            "host": host, "uniqueName": cam["uniqueName"], "nickname": cam.get("nickname"),
            "csi": cam.get("isCSICamera"), "probedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
            "results": {r.key: asdict(r) for r in results},
        }
        RESULTS_DIR.mkdir(exist_ok=True)
        safe = "".join(ch if ch.isalnum() else "_" for ch in f"{host}_{cam.get('nickname') or cam['uniqueName']}")
        path = RESULTS_DIR / f"{safe}_probe.json"
        if path.exists():  # merge with earlier probes of other settings
            old = json.loads(path.read_text())
            old["results"].update(out["results"])
            out["results"] = old["results"]
        path.write_text(json.dumps(out, indent=2))

        log("")
        for r in results:
            if r.responds:
                log(f"{r.key}: effective range {r.effective_min:g} .. {r.effective_max:g} "
                    "(values outside this do nothing more)")
            else:
                log(f"{r.key}: no effect")
            for n in r.notes:
                log(f"  ! {n}")
        log(f"Saved to {path}")
        return 0
    finally:
        await client.close()
