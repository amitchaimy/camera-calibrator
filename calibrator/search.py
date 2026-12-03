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
    decimate_values: tuple[int, ...] = (1, 2)  # higher decimation loses far tags
    positions: int = 1  # >1: multi-position wizard (see wizard.py)


# Pipeline settings that give the detector the best chance to find a small/far tag.
SENSITIVE_PIPELINE = {"decimate": 1, "blur": 0.0, "refineEdges": True}
MIN_TAG_PX = 20  # below ~20 px across (after decimation) 36h11 tags are rarely decoded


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
        self.advice: list[str] = []  # plain-language notes for the report
        self.frame_px = (int(mode.get("width") or 0), int(mode.get("height") or 0))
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
                        + ((len(self.cfg.decimate_values) + 14 + (5 if self.cfg.expected_tags else 0))
                           if tune_pipe else 0) + 1)
        self.on_event({"type": "plan", "camera": self.guard.name, "planned": self.planned})

        self.log("  baseline (current settings)")
        baseline = await self.trial({}, "baseline", image=True)

        if ps.get("cameraAutoExposure"):
            await self.guard.apply(cameraAutoExposure=False)
            await asyncio.sleep(5)  # Arducam sensors: PhotonVision toggles AE with 2x2 s sleeps

        # 0. If a tag is missed now, search the camera settings with the most sensitive detector
        #    settings, otherwise a far tag is invisible in every trial and the search is blind.
        #    (Decimate etc. are tuned again at the end, so this costs nothing if not needed.)
        hard_case = not self.expected or baseline.worst_tag_rate(self.expected) < 0.9
        if tune_pipe and hard_case:
            sens = {k: v for k, v in SENSITIVE_PIPELINE.items() if k in ps}
            self.log(f"  a tag is missed at the current settings: searching with the most sensitive "
                     f"detector settings first ({', '.join(f'{k}={v}' for k, v in sens.items())})")
            await self.guard.apply(**sens)

        # 1. exposure (log scale over the camera's real range)
        w = await self.sweep("cameraExposureRaw", grid, image=True)
        if self._missing_tags():
            w = await self._rescue(grid, w) or w
        if not self._seen_any():
            raise CalibrationError(self._not_found_message())
        if "cameraExposureRaw" not in self.ignored and w.settings.get("cameraExposureRaw") in grid:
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
            await self.sweep("decimate", list(self.cfg.decimate_values))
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
        self._diagnose(final)
        return baseline, final

    # ---- far / hard tags ----
    def _best_rates(self) -> dict[int, float]:
        """Best detection rate each expected tag reached in any trial so far."""
        best_r = {t: 0.0 for t in self.expected}
        for tr in self.trials:
            for tid, r in tr.tag_rates(self.expected).items():
                best_r[tid] = max(best_r[tid], r)
        return best_r

    def _seen_any(self) -> bool:
        return bool(self.expected) and any(r > 0 for r in self._best_rates().values())

    def _missing_tags(self) -> list[int]:
        return sorted(t for t, r in self._best_rates().items() if r == 0)

    async def _rescue(self, grid: list[float], current: TrialResult) -> TrialResult | None:
        """Exposure alone didn't reveal every tag: try exposure x gain together (a far tag is
        small and dim, it often needs more gain than the near one)."""
        ps = self.client.cameras[self.guard.name]["currentPipelineSettings"]
        gr = self.gain_range()
        if not gr or {"cameraExposureRaw", "cameraGain"} & self.ignored:
            return None
        lo, hi = gr
        gains = sorted({int(round(lo + (hi - lo) * f)) for f in (0.5, 1.0)} - {ps.get("cameraGain")})
        exps = sorted({grid[len(grid) // 4], grid[len(grid) // 2], grid[(3 * len(grid)) // 4]})
        combos = [{"cameraGain": g, "cameraExposureRaw": e} for g in gains for e in exps]
        self.log(f"  tag(s) {self._missing_tags()} not seen yet: trying exposure x gain together")
        self.planned += len(combos)
        ts = [await self.trial(c, f"gain={c['cameraGain']} exp={c['cameraExposureRaw']:g}", image=True)
              for c in combos]
        winner = best(ts + [current], self.expected, self.constraints)
        keep = {k: winner.settings[k] for k in ("cameraGain", "cameraExposureRaw")}
        await self.guard.apply(**keep)
        self.log(f"  -> {keep}")
        return winner

    def _tag_px(self, tid: int) -> float | None:
        """Approximate tag width in pixels from the largest area PhotonVision reported."""
        areas = [t.tag_area_pct[tid] for t in self.trials if tid in t.tag_area_pct]
        w, h = self.frame_px
        if not areas or not w or not h:
            return None
        return math.sqrt(max(areas) / 100.0 * w * h)

    def _not_found_message(self) -> str:
        if not self.expected:
            return ("No AprilTags were seen at any exposure, even with decimate 1. Put a tag in view of the "
                    "camera and check the pipeline is an AprilTag pipeline with the right tag family (36h11).")
        return (f"None of the tags {sorted(self.expected)} were seen at any exposure or gain, even with "
                "decimate 1. Check the tag IDs, the tag family (36h11), the focus, and that the tag is in "
                "the camera's view. A tag that is too far for this resolution can't be seen at any setting.")

    def _diagnose(self, final: TrialResult) -> None:
        rates = final.tag_rates(self.expected)
        res = f"{self.frame_px[0]}x{self.frame_px[1]}" if all(self.frame_px) else "this resolution"
        dec = int(final.settings.get("decimate") or 1)
        for tid in sorted(rates):
            px = self._tag_px(tid)
            size = f" (about {px:.0f} px wide)" if px else ""
            if self._best_rates().get(tid, 0) == 0:
                self.advice.append(
                    f"Tag {tid} was never detected with any setting. It is probably too small at {res}: "
                    f"move it closer or use a bigger tag, check the focus, or pick a higher resolution "
                    f"video mode in PhotonVision (this tool doesn't change resolution).")
            elif rates[tid] < self.constraints.min_detect_rate:
                tip = (f"it is only{size} in the image; tags under ~{MIN_TAG_PX} px are hard to decode"
                       if px and px < 2 * MIN_TAG_PX else "lighting or motion may be the limit")
                self.advice.append(f"Tag {tid} is detected {100 * rates[tid]:.0f}% of the time: {tip}. "
                                   "A higher resolution video mode or a closer/bigger tag would help.")
            elif px and dec >= 2 and px / dec < MIN_TAG_PX * 1.5:
                self.advice.append(f"Tag {tid} is{size} - close to the limit at decimate {dec}. "
                                   "If it must be seen from farther away, use decimate 1.")
        for a in self.advice:
            self.log(f"  ! {a}")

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
                  expected: set[int], ignored: set[str] = frozenset(), advice: list[str] = ()) -> str:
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
                f"detect {100 * t.detect_rate(expected):5.1f}% ({_per_tag(t, expected)})  "
                f"jitter {(t.yaw_jitter_deg or 0):.3f} deg")
    out += ["", f"  before: {m(baseline)}", f"  after:  {m(final)}",
            f"  tags used: {sorted(expected)}"]
    if ignored:
        out.append(f"  ! the camera ignored: {', '.join(LABELS.get(k, k) for k in sorted(ignored))} "
                   "(kept unchanged; check the camera/driver supports manual control)")
    for a in advice:
        out.append(f"  ! {a}")
    if not final.feasible:
        out.append("  ! no settings met every target: " + "; ".join(final.violations))
        if any(v.startswith("FPS") for v in final.violations):
            out.append("    FPS is likely limited by the coprocessor at this resolution (resolution is "
                       "not changed by this tool).")
    return "\n".join(out)


def _per_tag(t: TrialResult, expected: set[int]) -> str:
    return ", ".join(f"tag {tid} {100 * r:.0f}%" for tid, r in sorted(t.tag_rates(expected).items()))


def _metrics(t: TrialResult, expected: set[int]) -> dict[str, Any]:
    return {"fps": t.fps_mean, "latency_p95": t.latency_p95_ms, "detect": t.detect_rate(expected),
            "tag_detect": {str(k): v for k, v in sorted(t.tag_rates(expected).items())},
            "jitter": t.yaw_jitter_deg, "feasible": t.feasible, "violations": t.violations}


async def run_calibrate(host: str, port: int, camera: str | None, cfg: SearchConfig, apply: bool,
                        log=print, on_event=None, wait_for_user=None) -> int:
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
                positions: list[dict[str, Any]] = []
                if cfg.positions > 1:
                    from .wizard import console_wait_for_user, run_positions
                    final, positions = await run_positions(cal, final, cfg.positions,
                                                           wait_for_user or console_wait_for_user, log, on_event)
                report = render_report(cam, guard.original, baseline, final, cal.expected, cal.ignored,
                                       cal.advice)
                log(report)
                RESULTS_DIR.mkdir(exist_ok=True)
                path = RESULTS_DIR / f"{_safe_name(host, cam.get('nickname') or cam['uniqueName'])}_calibration.json"
                result_event = {
                    "type": "result", "camera": cam["uniqueName"], "nickname": cam.get("nickname"),
                    "host": host, "port": port, "pipelineIndex": guard.pipeline_index,
                    "original": guard.original, "recommended": final.settings,
                    "labels": LABELS, "ignored": sorted(cal.ignored), "tags": sorted(cal.expected), "advice": cal.advice,
                    "positions": positions,
                    "before": _metrics(baseline, cal.expected), "after": _metrics(final, cal.expected),
                    "path": str(path), "applied": False,
                }
                path.write_text(json.dumps({
                    "host": host, "port": port, "uniqueName": cam["uniqueName"], "nickname": cam.get("nickname"),
                    "pipelineIndex": guard.pipeline_index,
                    "at": time.strftime("%Y-%m-%d %H:%M:%S"), "expectedTags": sorted(cal.expected),
                    "constraints": asdict(cal.constraints), "advice": cal.advice, "positions": positions,
                    "original": guard.original,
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
