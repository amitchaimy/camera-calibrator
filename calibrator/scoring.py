"""Turn a trial into a score.

Hard constraints (agreed with the team): FPS >= 90% of the target FPS, p95 latency <= 30 ms,
detection rate >= 98% for EVERY expected tag (the far one included). Trials that break them are "infeasible"; if nothing is feasible we still
rank by how badly the constraints are broken, so you get the closest settings plus the reason.

Among feasible trials, higher is better:
  average detection (25) + worst tag's detection (25) + low yaw/pitch jitter (20) + low pose ambiguity (10)
  + FPS headroom (10) + low latency (10) - long exposure (5, motion blur)
  - clipped pixels (up to 10) - false-positive tags (up to 30)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .trial import TrialResult


@dataclass
class Constraints:
    target_fps: float
    fps_ratio: float = 0.9
    max_latency_ms: float = 30.0
    min_detect_rate: float = 0.98
    exposure_min: float = 1.0
    exposure_max: float = 100.0


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def evaluate(t: TrialResult, expected: set[int], c: Constraints) -> TrialResult:
    t.violations = [v for v in t.violations if v.startswith("no pipeline")]
    if t.samples == 0:
        t.feasible, t.score = False, -1e9
        return t

    det = t.detect_rate(expected)
    worst = t.worst_tag_rate(expected)  # the far tag must not hide behind an easy near one
    fps_floor = c.fps_ratio * c.target_fps
    over = 0.0  # how much the constraints are broken, normalised
    if t.fps_mean < fps_floor:
        t.violations.append(f"FPS {t.fps_mean:.0f} < {fps_floor:.0f}")
        over += (fps_floor - t.fps_mean) / fps_floor
    if t.latency_p95_ms > c.max_latency_ms:
        t.violations.append(f"latency p95 {t.latency_p95_ms:.0f} ms > {c.max_latency_ms:.0f} ms")
        over += (t.latency_p95_ms - c.max_latency_ms) / c.max_latency_ms
    if worst < c.min_detect_rate:
        rates = t.tag_rates(expected)
        hard = min(rates, key=rates.get) if rates else None
        which = f" (tag {hard})" if hard is not None and len(rates) > 1 else ""
        t.violations.append(f"detection{which} {100 * worst:.0f}% < {100 * c.min_detect_rate:.0f}%")
        over += (c.min_detect_rate - worst) * 2 + (c.min_detect_rate - det)

    jit = [j for j in (t.yaw_jitter_deg, t.pitch_jitter_deg) if j is not None]
    jitter = sum(jit) / len(jit) if jit else 0.5
    amb = t.ambiguity_mean if t.ambiguity_mean is not None else 0.2
    exp = float(t.settings.get("cameraExposureRaw") or c.exposure_min)
    lo, hi = math.log(max(c.exposure_min, 1e-3)), math.log(max(c.exposure_max, c.exposure_min + 1))
    exp_frac = _clamp01((math.log(max(exp, 1e-3)) - lo) / (hi - lo)) if hi > lo else 0.0
    clipped = t.image.clipped_high_pct if t.image else 0.0

    s = (25 * det + 25 * worst
         + 20 * (1 - _clamp01(jitter / 0.5))
         + 10 * (1 - _clamp01(amb / 0.2))
         + 10 * min(t.fps_mean / max(c.target_fps, 1), 1.1)
         + 10 * (1 - _clamp01(t.latency_p95_ms / c.max_latency_ms))
         - 5 * exp_frac
         - 10 * _clamp01(clipped / 50)
         - 30 * t.unexpected_rate(expected))
    t.feasible = not t.violations
    t.score = s if t.feasible else s - 1000 * (1 + over)
    return t


def best(trials: list[TrialResult], expected: set[int], c: Constraints) -> TrialResult:
    for t in trials:
        evaluate(t, expected, c)
    return max(trials, key=lambda t: t.score if t.score is not None else -1e18)
