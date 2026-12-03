"""Multi-position calibration ("wizard"): settings that work everywhere, not just in one scene.

A full search per position would mean moving the tag dozens of times, so instead:
  1. the normal search runs at position 1 and finds a winner W;
  2. a fixed set of ~12 candidates is built around W (shorter/longer exposure, more/less gain,
     decimate 1<->2, most sensitive detector settings, lower decision margin);
  3. every candidate is measured at position 1, then the user moves the tag/robot (far, angled,
     other lighting...) and every candidate is measured again, at each position;
  4. the winner is the candidate whose WORST position scores best (max-min). W keeps its place
     unless another candidate is better by a clear margin.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .scoring import evaluate
from .search import SENSITIVE_PIPELINE, Calibrator, _round_exp
from .trial import TrialResult, run_trial

TUNED_KEYS = ("cameraExposureRaw", "cameraGain", "cameraBrightness", "decimate", "threads", "refineEdges",
              "blur", "numIterations", "decisionMargin")

SUGGESTIONS = [
    "Far: put a tag at the farthest distance you need to see it from.",
    "Angle: turn the tag (or the robot) so the camera sees it from a steep side angle.",
    "Light: move to a brighter or darker spot (near a window, under a lamp, in shadow).",
    "Close: put a tag near the camera, partly toward the edge of the image.",
    "Anything else your robot will face on the field.",
]

WaitForUser = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass
class Position:
    name: str
    tags: set[int] | None  # None: any tag seen counts
    trials: list[TrialResult] = field(default_factory=list)
    expected: set[int] = field(default_factory=set)


def make_candidates(cal: Calibrator, winner: dict[str, Any]) -> list[dict[str, Any]]:
    base = {k: winner[k] for k in TUNED_KEYS if k in winner}
    out: list[dict[str, Any]] = [dict(base)]

    def var(**ch: Any) -> None:
        c = {**base, **ch}
        if c not in out:
            out.append(c)

    e = base.get("cameraExposureRaw")
    if e is not None and "cameraExposureRaw" not in cal.ignored:
        for f in (0.5, 0.7, 1.4, 2.0):
            var(cameraExposureRaw=_round_exp(min(max(e * f, cal.exp_min), cal.exp_max)))
    g, gr = base.get("cameraGain"), cal.gain_range()
    if g is not None and g >= 0 and gr and "cameraGain" not in cal.ignored:
        lo, hi = gr
        step = (hi - lo) * 0.25
        up = int(round(min(g + step, hi)))
        var(cameraGain=int(round(max(g - step, lo))))
        var(cameraGain=up)
        if e is not None and "cameraExposureRaw" not in cal.ignored:  # same brightness, less blur
            var(cameraExposureRaw=_round_exp(max(e * 0.6, cal.exp_min)), cameraGain=up)
    if "decimate" in base:
        for d in cal.cfg.decimate_values:
            if d != base["decimate"]:
                var(decimate=d)
        var(**{k: v for k, v in SENSITIVE_PIPELINE.items() if k in base})
    if "decisionMargin" in base and cal.cfg.expected_tags:
        var(decisionMargin=max(5, int(base["decisionMargin"]) // 2))
    return out


def _describe(c: dict[str, Any], base: dict[str, Any]) -> str:
    diff = [f"{k.replace('camera', '').replace('Raw', '')}={v:g}" if isinstance(v, float)
            else f"{k.replace('camera', '').replace('Raw', '')}={v}" for k, v in c.items() if base.get(k) != v]
    return ", ".join(diff) or "winner"


async def _measure(cal: Calibrator, cand: dict[str, Any], label: str) -> TrialResult:
    cur = cal.client.cameras[cal.guard.name]["currentPipelineSettings"]
    changes = {k: v for k, v in cand.items() if cur.get(k) != v}
    t = await run_trial(cal.client, cal.guard, changes, label=label, settle_s=cal.cfg.settle_s,
                        duration_s=cal.cfg.duration_s, measure_image=cal._measure)
    cal.trials.append(t)
    return t


def _score(pos: Position, cal: Calibrator) -> None:
    pos.expected = set(pos.tags) if pos.tags else {i for t in pos.trials for i in t.tags_seen}
    for t in pos.trials:
        evaluate(t, pos.expected, cal.constraints)


async def run_positions(cal: Calibrator, winner: TrialResult, n_positions: int, wait_for_user: WaitForUser,
                        log=print, on_event=None) -> tuple[TrialResult, list[dict[str, Any]]]:
    on_event = on_event or (lambda e: None)
    cands = make_candidates(cal, winner.settings)
    base = cands[0]
    cal.planned += len(cands) * n_positions
    on_event({"type": "plan", "camera": cal.guard.name, "planned": cal.planned})
    log(f"\n  Multi-position check: {len(cands)} candidate settings, measured at every position")

    positions: list[Position] = []
    tags: set[int] | None = set(cal.cfg.expected_tags) if cal.cfg.expected_tags else None
    for n in range(1, n_positions + 1):
        if n > 1:
            ans = await wait_for_user({
                "type": "wizard_step", "camera": cal.guard.name, "position": n, "of": n_positions,
                "suggestion": SUGGESTIONS[min(n - 2, len(SUGGESTIONS) - 1)],
                "tags": sorted(tags) if tags else []})
            if (ans or {}).get("action") == "finish":
                log("  (no more positions)")
                break
            new = {int(x) for x in (ans or {}).get("tags") or []}
            tags = new or tags
        pos = Position(f"Position {n}", set(tags) if tags else None)
        log(f"  {pos.name}: tags {sorted(tags) if tags else 'any'}")
        for i, c in enumerate(cands):
            t = await _measure(cal, c, f"P{n} {_describe(c, base)}")
            pos.trials.append(t)
            det = t.detect_rate(pos.tags) if pos.tags else (1.0 if t.tags_seen else 0.0)
            on_event({"type": "trial", "camera": cal.guard.name, "n": len(cal.trials),
                      "planned": max(cal.planned, len(cal.trials)), "label": t.label,
                      "fps": t.fps_mean, "latency_p95": t.latency_p95_ms, "detect": det,
                      "jitter": t.yaw_jitter_deg, "score": None, "feasible": None,
                      "violations": t.violations, "image_mean": t.image.mean if t.image else None})
        _score(pos, cal)
        if not any(t.tags_seen for t in pos.trials):
            msg = (f"At {pos.name} no tag was seen with any of the candidate settings, so it was left out. "
                   "Check that the tag is in view (and not too far for this resolution).")
            log(f"  ! {msg}")
            cal.advice.append(msg)
            continue
        positions.append(pos)

    # max-min: the candidate whose worst position is best
    worst = [min(p.trials[i].score for p in positions) for i in range(len(cands))]
    pick = max(range(len(cands)), key=lambda i: worst[i])
    if worst[pick] - worst[0] < cal.MIN_GAIN:
        pick = 0
    chosen = cands[pick]
    cur = cal.client.cameras[cal.guard.name]["currentPipelineSettings"]
    await cal.guard.apply(**{k: v for k, v in chosen.items() if cur.get(k) != v})
    log(f"  -> best in the worst position: {_describe(chosen, base)}"
        + ("" if pick == 0 else " (changed from the single-position winner)"))

    rows = []
    for p in positions:
        t, w0 = p.trials[pick], p.trials[0]
        rows.append({"name": p.name, "tags": sorted(p.expected),
                     "detect": t.detect_rate(p.expected), "worst_tag": t.worst_tag_rate(p.expected),
                     "tag_detect": {str(k): v for k, v in sorted(t.tag_rates(p.expected).items())},
                     "fps": t.fps_mean, "latency_p95": t.latency_p95_ms, "jitter": t.yaw_jitter_deg,
                     "feasible": t.feasible, "violations": t.violations,
                     "single_winner_detect": w0.detect_rate(p.expected)})
        log(f"    {p.name:<12} detect {100 * rows[-1]['detect']:5.1f}%  worst tag "
            f"{100 * rows[-1]['worst_tag']:5.1f}%  fps {t.fps_mean:5.1f}  p95 {t.latency_p95_ms:5.1f} ms"
            + ("" if t.feasible else "  x " + "; ".join(t.violations)))
        if not t.feasible:
            cal.advice.append(f"{p.name}: no candidate met every target ({'; '.join(t.violations)}).")

    final = positions[0].trials[pick] if positions and positions[0].name == "Position 1" else winner
    if final is not winner:
        evaluate(final, positions[0].expected, cal.constraints)
    return final, rows


async def console_wait_for_user(step: dict[str, Any]) -> dict[str, Any]:
    print(f"\n>>> Position {step['position']} of {step['of']}. {step['suggestion']}")
    print("    Move the tag/robot, keep everything still, then type the tag IDs in view and press Enter")
    print(f"    (Enter alone = same tags {step['tags'] or '(any)'}; type 'done' to finish now).")
    line = (await asyncio.to_thread(input, "    tags> ")).strip().lower()
    if line in ("done", "d", "finish", "q"):
        return {"action": "finish"}
    return {"action": "continue", "tags": [int(x) for x in line.replace(" ", ",").split(",") if x.isdigit()]}
