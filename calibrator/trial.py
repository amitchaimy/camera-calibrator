"""One measurement trial: apply settings, let the camera settle, record live results.

Data comes from PhotonVision's websocket results (10 Hz sample of the pipeline: fps, latency,
targets with yaw/pitch/ambiguity/fiducialId). No NetworkTables / roboRIO needed, so this works
on a bench with just the coprocessor and a camera.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .pv_client import PhotonVisionClient
from .safety import SettingsGuard
from .schema import snapshot
from .stream import FrameStats


@dataclass
class TrialResult:
    settings: dict[str, Any]  # full writable settings in effect during the trial
    changed: dict[str, Any]  # what this trial changed
    label: str
    samples: int
    fps_mean: float
    fps_min: float
    latency_mean_ms: float
    latency_p95_ms: float
    sample_tags: list[list[int]] = field(default_factory=list)  # tag ids seen per sample
    yaw_jitter_deg: float | None = None  # mean per-tag std of yaw: noise of detections
    pitch_jitter_deg: float | None = None
    ambiguity_mean: float | None = None
    tag_area_pct: dict[int, float] = field(default_factory=dict)  # mean target area (% of image) per tag
    image: FrameStats | None = None
    cpu_temp: float | None = None
    cpu_util: float | None = None
    score: float | None = None
    feasible: bool | None = None
    violations: list[str] = field(default_factory=list)

    def detect_rate(self, expected: set[int]) -> float:
        if not expected or not self.sample_tags:
            return 0.0
        return statistics.fmean(len(expected & set(s)) / len(expected) for s in self.sample_tags)

    def tag_rates(self, expected: set[int]) -> dict[int, float]:
        """Fraction of samples in which each expected tag was seen."""
        if not self.sample_tags:
            return {t: 0.0 for t in expected}
        return {t: statistics.fmean(1.0 if t in s else 0.0 for s in self.sample_tags) for t in expected}

    def worst_tag_rate(self, expected: set[int]) -> float:
        """Detection rate of the hardest tag (usually the far one)."""
        rates = self.tag_rates(expected)
        return min(rates.values()) if rates else 0.0

    def unexpected_rate(self, expected: set[int]) -> float:
        """Fraction of samples containing a tag that is NOT expected (false positives)."""
        if not expected or not self.sample_tags:
            return 0.0
        return statistics.fmean(1.0 if set(s) - expected else 0.0 for s in self.sample_tags)

    @property
    def tags_seen(self) -> set[int]:
        return {t for s in self.sample_tags for t in s}


def _jitter(samples, key: str) -> float | None:
    per_tag: dict[int, list[float]] = {}
    for s in samples:
        for t in s.targets:
            tid = t.get("fiducialId", -1)
            if tid is not None and tid >= 0 and key in t:
                per_tag.setdefault(tid, []).append(float(t[key]))
    stds = [statistics.pstdev(v) for v in per_tag.values() if len(v) >= 3]
    return statistics.fmean(stds) if stds else None


def _areas(samples) -> dict[int, float]:
    per_tag: dict[int, list[float]] = {}
    for s in samples:
        for t in s.targets:
            tid = t.get("fiducialId", -1)
            if tid is not None and tid >= 0 and t.get("area") is not None:
                per_tag.setdefault(tid, []).append(float(t["area"]))
    return {tid: statistics.fmean(v) for tid, v in per_tag.items()}


async def run_trial(client: PhotonVisionClient, guard: SettingsGuard, changes: dict[str, Any], *,
                    label: str = "", settle_s: float = 1.0, duration_s: float = 3.0,
                    measure_image: Callable[[], Awaitable[FrameStats]] | None = None) -> TrialResult:
    name = guard.name
    if changes:
        await guard.apply(**changes)
    await asyncio.sleep(settle_s)
    client.clear_samples(name)
    t0 = time.monotonic()
    await asyncio.sleep(duration_s)
    samples = [s for s in client._samples.get(name, ()) if s.t >= t0]

    settings = snapshot(client.cameras[name].get("currentPipelineSettings") or {})

    if not samples:
        res = TrialResult(settings, dict(changes), label, 0, 0.0, 0.0, 0.0, 0.0)
        res.violations.append("no pipeline results (camera disconnected or pipeline stalled)")
        return res

    fps = [s.fps for s in samples]
    lat = sorted(s.latency_ms for s in samples)
    amb = [t["ambiguity"] for s in samples for t in s.targets if t.get("ambiguity", -1) >= 0]
    res = TrialResult(
        settings=settings,
        changed=dict(changes),
        label=label,
        samples=len(samples),
        fps_mean=statistics.fmean(fps),
        fps_min=min(fps),
        latency_mean_ms=statistics.fmean(lat),
        latency_p95_ms=lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))],
        sample_tags=[sorted({t.get("fiducialId") for t in s.targets
                             if t.get("fiducialId") is not None and t.get("fiducialId") >= 0})
                     for s in samples],
        yaw_jitter_deg=_jitter(samples, "yaw"),
        pitch_jitter_deg=_jitter(samples, "pitch"),
        ambiguity_mean=statistics.fmean(amb) if amb else None,
        tag_area_pct=_areas(samples),
        cpu_temp=client.metrics.get("cpuTemp"),
        cpu_util=client.metrics.get("cpuUtil"),
    )
    if measure_image is not None:  # after the live window: streaming costs coprocessor CPU
        try:
            res.image = await measure_image()
        except Exception:
            res.image = None
    return res
