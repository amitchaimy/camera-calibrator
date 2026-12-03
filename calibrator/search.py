"""Staged search for the best camera + AprilTag pipeline settings, and the `calibrate` command.

Stages (each sweep keeps the best value, then moves on — coordinate search):
  0. baseline with the current settings (for the before/after report)
  1. exposure, log-spaced over the camera's real range, then refined around the best point
  2. gain over its effective range (from `probe` results if available)
  3. exposure refined again at the chosen gain
  4. brightness
  5. AprilTag pipeline: decimate, threads, refine edges, blur, pose iterations,
     decision margin (only with --tags, since it needs known tag ids to see false positives)
  6. confirmation run of the winner, twice as long
Resolution / video mode is never changed.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .probe import RESULTS_DIR
from .errors import CalibrationError
from .pv_client import PhotonVisionClient
from .ranges import current_video_mode
from .safety import SettingsGuard
from .schema import is_apriltag_pipeline, snapshot
from .scoring import Constraints, best, evaluate
from .stream import measure_image
from .trial import TrialResult, run_trial


@dataclass
class SearchConfig:
    settle_s: float = 1.0
    duration_s: float = 3.0
    expected_tags: set[int] | None = None
    tune_pipeline: bool = True
    use_image: bool = True
    fps_ratio: float = 0.9
    max_latency_ms: float = 30.0
    min_detect_rate: float = 0.98
    exposure_points: int = 8


def log_space(lo: float, hi: float, n: int) -> list[float]:
    lo = max(lo, 1e-3)
    if n <= 1 or hi <= lo:
        return [lo]
    return [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]


def _round_exp(v: float) -> float:
    return float(round(v, 1) if v < 10 else round(v))


def _safe_name(*parts: Any) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in "_".join(str(p) for p in parts))


class Calibrator:
    MIN_GAIN = 1.0  # score points a new value must win by to replace the current one

    def __init__(self, client: PhotonVisionClient, guard: SettingsGuard, cam: dict[str, Any],
                 cfg: SearchConfig, log=print, on_event=None):
        self.client, self.guard, self.cam, self.cfg, self.log = client, guard, cam, cfg, log
        self.on_event = on_event or (lambda e: None)
        self.planned = 0  # estimated number of trials, for progress bars
        ps = cam.get("currentPipelineSettings") or {}
        mode = current_video_mode(cam) or {}
        target_fps = float(mode.get("fps") or 30)
        if (cam.get("fpsLimit") or -1) > 0:
            target_fps = min(target_fps, float(cam["fpsLimit"]))
        self.exp_min = float(cam.get("minExposureRaw") or ps.get("cameraMinExposureRaw") or 1)
        self.exp_max = float(cam.get("maxExposureRaw") or ps.get("cameraMaxExposureRaw") or 100)
        if cam.get("isCSICamera"):  # microseconds: exposure longer than a frame cuts FPS
            self.exp_max = min(self.exp_max, 1e6 / target_fps)
        self.constraints = Constraints(target_fps, cfg.fps_ratio, cfg.max_latency_ms, cfg.min_detect_rate,
                                       self.exp_min, self.exp_max)
        self.expected: set[int] = set(cfg.expected_tags or ())
        self.trials: list[TrialResult] = []
        self.ignored: set[str] = set()  # camera settings the camera turned out to ignore
        port = cam.get("inputStreamPort")
        self._measure = (lambda: measure_image(client.host, int(port))) if (cfg.use_image and port) else None

    # ---- helpers ----
    async def trial(self, changes: dict[str, Any], label: str, *, image: bool = False,
                    duration: float | None = None) -> TrialResult:
        t = await run_trial(self.client, self.guard, changes, label=label, settle_s=self.cfg.settle_s,
                            duration_s=duration or self.cfg.duration_s,
                            measure_image=self._measure if image else None)
        if self.cfg.expected_tags is None:
            self.expected |= t.tags_seen
        evaluate(t, self.expected, self.constraints)
        self.trials.append(t)
        det = t.detect_rate(self.expected)
        self.log(f"    {label:<28} fps {t.fps_mean:5.1f}  p95 {t.latency_p95_ms:5.1f} ms  "
                 f"det {100 * det:5.1f}%  jitter {(t.yaw_jitter_deg or 0):.3f}  "
                 f"score {t.score:8.1f}{'' if t.feasible else '  x ' + '; '.join(t.violations)}")
        self.on_event({
            "type": "trial", "camera": self.guard.name, "n": len(self.trials),
            "planned": max(self.planned, len(self.trials)), "label": label,
            "fps": t.fps_mean, "latency_p95": t.latency_p95_ms, "detect": det,
            "jitter": t.yaw_jitter_deg, "score": t.score, "feasible": t.feasible,
            "violations": t.violations, "image_mean": t.image.mean if t.image else None,
        })
        return t

    async def sweep(self, key: str, values: list[Any], *, image: bool = False) -> TrialResult:
        """Try each value, keep the best. The value already in use wins unless another one is
        better by more than `MIN_GAIN` points, so measurement noise doesn't flip settings."""
        incumbent = self.client.cameras[self.guard.name]["currentPipelineSettings"].get(key)
        self.log(f"  sweeping {key}: {', '.join(f'{v:g}' if isinstance(v, float) else str(v) for v in values)}")
        ts = [await self.trial({key: v}, f"{key}={v:g}" if isinstance(v, float) else f"{key}={v}", image=image)
              for v in values]
        winner = best(ts, self.expected, self.constraints)
        inc = next((t for t in ts if t.settings.get(key) == incumbent), None)
        if inc is not None and inc.feasible == winner.feasible and winner.score - inc.score < self.MIN_GAIN:
            winner = inc
        # A camera setting that doesn't change the image is being ignored by the camera/driver:
        # differences in score are just noise, so keep what was there.
        means = [t.image.mean for t in ts if t.image is not None]
        if key.startswith("camera") and len(means) == len(ts) >= 3 and max(means) - min(means) < 3.0:
            self.log(f"  ! {key} has NO effect on the image (brightness {min(means):.0f}-{max(means):.0f}); "
                     f"the camera ignores it. Keeping {incumbent}.")
            self.ignored.add(key)
            await self.guard.apply(**{key: incumbent})
            return inc or winner
        await self.guard.apply(**{key: winner.settings[key]})  # leave the camera on the winner
        self.log(f"  -> {key} = {winner.settings[key]}")
        return winner

    def gain_range(self) -> tuple[float, float] | None:
        ps = self.cam.get("currentPipelineSettings") or {}
        if float(ps.get("cameraGain", -1)) < 0:
            return None
        path = RESULTS_DIR / f"{_safe_name(self.client.host, self.cam.get('nickname') or self.cam['uniqueName'])}_probe.json"
        try:
            g = json.loads(path.read_text())["results"]["cameraGain"]
            if g.get("responds"):
                self.log(f"  using probed gain range {g['effective_min']:g}..{g['effective_max']:g} from {path}")
                return float(g["effective_min"]), float(g["effective_max"])
        except (OSError, KeyError, ValueError):
            pass
        return 0.0, 100.0

    # ---- the search ----
    async def run(self) -> tuple[TrialResult, TrialResult]:
        ps = self.cam.get("currentPipelineSettings") or {}
        grid = sorted({_round_exp(v) for v in log_space(self.exp_min, self.exp_max, self.cfg.exposure_points)})
        tune_pipe = self.cfg.tune_pipeline and "decimate" in ps
        self.planned = (1 + len(grid) + 4 + (9 if self.gain_range() else 0) + 5
                        + ((18 + (5 if self.cfg.expected_tags else 0)) if tune_pipe else 0) + 1)
        self.on_event({"type": "plan", "camera": self.guard.name, "planned": self.planned})

        self.log("  baseline (current settings)")
        baseline = await self.trial({}, "baseline", image=True)

        if ps.get("cameraAutoExposure"):
            await self.guard.apply(cameraAutoExposure=False)
            await asyncio.sleep(5)  # Arducam sensors: PhotonVision toggles AE with 2x2 s sleeps

        # 1. exposure (log scale over the camera's real range)
        w = await self.sweep("cameraExposureRaw", grid, image=True)
        if not self.expected:
            raise CalibrationError("No AprilTags were seen at any exposure. Put a tag in view of the camera "
                             "(or check the pipeline is an AprilTag pipeline with the right tag family).")
        if "cameraExposureRaw" not in self.ignored:
            await self._refine_exposure(grid, w.settings["cameraExposureRaw"])

        # 2. gain, 3. exposure again
        gr = self.gain_range()
        if gr:
            lo, hi = gr
            await self.sweep("cameraGain", sorted({int(round(lo + (hi - lo) * i / 5)) for i in range(6)}), image=True)
        if gr and not self.ignored & {"cameraExposureRaw", "cameraGain"}:
            e = float(self.guard.client.cameras[self.guard.name]["currentPipelineSettings"]["cameraExposureRaw"])
            await self.sweep("cameraExposureRaw",
                             sorted({_round_exp(min(max(e * f, self.exp_min), self.exp_max)) for f in (0.7, 1.0, 1.4)}),
                             image=True)

        # 4. brightness
        await self.sweep("cameraBrightness", [30, 40, 50, 60, 70], image=True)

        # 5. AprilTag pipeline settings
        if tune_pipe:
            await self.sweep("decimate", [1, 2, 3, 4])
            await self.sweep("threads", [1, 2, 3, 4, 6, 8])
            await self.sweep("refineEdges", [True, False])
            await self.sweep("blur", [0.0, 0.5, 1.0])
            await self.sweep("numIterations", [20, 40, 100])
            if self.cfg.expected_tags:
                await self.sweep("decisionMargin", [10, 20, 35, 50, 75])
            else:
                self.log("  (skipping decision margin: pass --tags to tune it)")

        # 6. confirm the combination the sweeps settled on (camera is already set to it)
        self.log("  confirming the chosen settings")
        final = await self.trial({}, "final", image=True, duration=2 * self.cfg.duration_s)
        if not final.feasible:  # one bad window (CPU hiccup, someone walked by) shouldn't decide it
            self.log("  confirmation missed a target; measuring once more")
            again = await self.trial({}, "final (retry)", image=True, duration=2 * self.cfg.duration_s)
            final = max((final, again), key=lambda t: t.score)
        evaluate(baseline, self.expected, self.constraints)
        return baseline, final

    async def _refine_exposure(self, grid: list[float], winner: float) -> None:
        i = grid.index(winner)
        lo = grid[max(i - 1, 0)]
        hi = grid[min(i + 1, len(grid) - 1)]
        pts = sorted({_round_exp(v) for v in log_space(lo, hi, 5)} - set(grid))
        if pts:
            await self.sweep("cameraExposureRaw", sorted(set(pts) | {winner}), image=True)


# ---------------- report ----------------
LABELS = {
    "cameraExposureRaw": "Exposure", "cameraGain": "Gain", "cameraBrightness": "Brightness",
    "cameraAutoExposure": "Auto exposure", "cameraRedGain": "Red AWB gain", "cameraBlueGain": "Blue AWB gain",
    "cameraAutoWhiteBalance": "Auto white balance", "cameraWhiteBalanceTemp": "White balance temp",
    "decimate": "Decimate", "blur": "Blur", "threads": "Threads", "decisionMargin": "Decision margin cutoff",
    "numIterations": "Pose iterations", "refineEdges": "Refine edges",
}


def render_report(cam: dict[str, Any], original: dict[str, Any], baseline: TrialResult, final: TrialResult,
                  expected: set[int], ignored: set[str] = frozenset()) -> str:
    out = [f"\n=== Recommended settings for '{cam.get('nickname')}' ===",
           "  (type these into the PhotonVision UI, or rerun with --apply)"]
    rows = []
    for k, label in LABELS.items():
        if k not in final.settings:
            continue
        before, after = original.get(k), final.settings[k]
        if isinstance(after, float):
            after = round(after, 2)
        mark = "  <- change" if before != final.settings[k] else ""
        rows.append(f"  {label:<24} {str(before):>10} -> {str(after):<10}{mark}")
    out += rows

    def m(t: TrialResult) -> str:
        return (f"fps {t.fps_mean:5.1f}  latency p95 {t.latency_p95_ms:5.1f} ms  "
                f"detect {100 * t.detect_rate(expected):5.1f}%  jitter {(t.yaw_jitter_deg or 0):.3f} deg")
    out += ["", f"  before: {m(baseline)}", f"  after:  {m(final)}",
            f"  tags used: {sorted(expected)}"]
    if ignored:
        out.append(f"  ! the camera ignored: {', '.join(LABELS.get(k, k) for k in sorted(ignored))} "
                   "(kept unchanged; check the camera/driver supports manual control)")
    if not final.feasible:
        out.append("  ! no settings met every target: " + "; ".join(final.violations))
        if any(v.startswith("FPS") for v in final.violations):
            out.append("    FPS is likely limited by the coprocessor at this resolution (resolution is "
                       "not changed by this tool).")
    return "\n".join(out)


def _metrics(t: TrialResult, expected: set[int]) -> dict[str, Any]:
    return {"fps": t.fps_mean, "latency_p95": t.latency_p95_ms, "detect": t.detect_rate(expected),
            "jitter": t.yaw_jitter_deg, "feasible": t.feasible, "violations": t.violations}


async def run_calibrate(host: str, port: int, camera: str | None, cfg: SearchConfig, apply: bool,
                        log=print, on_event=None) -> int:
    on_event = on_event or (lambda e: None)
    client = PhotonVisionClient(host, port)
    await client.connect()
    try:
        cams = [c for c in client.cameras.values()
                if camera is None or camera in (c.get("uniqueName"), c.get("nickname"))]
        if not cams:
            raise CalibrationError(f"No camera '{camera}' on {host}")
        rc = 0
        for cam in cams:
            ps = cam.get("currentPipelineSettings") or {}
            if not is_apriltag_pipeline(ps):
                log(f"Skipping '{cam.get('nickname')}': active pipeline is not an AprilTag pipeline")
                rc = 1
                continue
            if not cam.get("isConnected", True):
                log(f"Skipping '{cam.get('nickname')}': camera not connected")
                rc = 1
                continue
            log(f"\nCalibrating '{cam.get('nickname')}' on {host} (robot must be disabled; "
                "keep the tag(s) and camera still)")
            async with SettingsGuard(client, cam, log=log) as guard:
                cal = Calibrator(client, guard, cam, cfg, log, on_event)
                baseline, final = await cal.run()
                report = render_report(cam, guard.original, baseline, final, cal.expected, cal.ignored)
                log(report)
                RESULTS_DIR.mkdir(exist_ok=True)
                path = RESULTS_DIR / f"{_safe_name(host, cam.get('nickname') or cam['uniqueName'])}_calibration.json"
                result_event = {
                    "type": "result", "camera": cam["uniqueName"], "nickname": cam.get("nickname"),
                    "host": host, "port": port, "pipelineIndex": guard.pipeline_index,
                    "original": guard.original, "recommended": final.settings,
                    "labels": LABELS, "ignored": sorted(cal.ignored), "tags": sorted(cal.expected),
                    "before": _metrics(baseline, cal.expected), "after": _metrics(final, cal.expected),
                    "path": str(path), "applied": False,
                }
                path.write_text(json.dumps({
                    "host": host, "port": port, "uniqueName": cam["uniqueName"], "nickname": cam.get("nickname"),
                    "pipelineIndex": guard.pipeline_index,
                    "at": time.strftime("%Y-%m-%d %H:%M:%S"), "expectedTags": sorted(cal.expected),
                    "constraints": asdict(cal.constraints), "original": guard.original,
                    "recommended": final.settings, "baseline": asdict(baseline), "final": asdict(final),
                    "trials": [asdict(t) for t in cal.trials],
                }, indent=2, default=str))
                log(f"  full results: {path}")
                if apply:
                    want = {k: v for k, v in final.settings.items()}
                    await guard.apply(**want)
                    bad = await guard.verify(want)
                    if bad:
                        log(f"  ! some values did not stick: {bad}; restoring originals")
                        rc = 1
                    else:
                        guard.keep = True
                        result_event["applied"] = True
                        log("  Applied and verified. PhotonVision has saved them.")
                else:
                    log("  Not applied (suggest-only). Original settings will be restored.")
                on_event(result_event)
        return rc
    finally:
        await client.close()
