"""Export calibration results to JSON."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone


def export_calibration(
    best_params: tuple[float, float, float],
    score: float,
    score_history: list[float],
    num_iterations: int,
    mode: str = "photonvision",
    camera_ip: str = "",
    camera_index: int = 0,
    output_dir: str = ".",
) -> str:
    exposure, brightness, gain = best_params
    now = datetime.now(tz=timezone.utc)
    timestamp = now.strftime("%Y%m%d_%H%M%S")

    payload = {
        "calibration_tool_version": "1.0",
        "timestamp": now.isoformat(),
        "camera_mode": mode,
        "camera_ip": camera_ip,
        "camera_index": camera_index,
        "best_params": {
            "exposure_ms": int(round(exposure)),
            "brightness": int(round(brightness)),
            "gain": int(round(gain)),
        },
        "detection_score": round(score, 4),
        "optimizer_iterations": num_iterations,
        "score_history": [round(s, 4) for s in score_history],
    }

    filename = f"calibration_{timestamp}.json"
    path = os.path.join(output_dir, filename)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path
