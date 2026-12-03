"""Capture + AprilTag detection loop for test mode (runs in its own thread).

Uses robotpy-apriltag = WPILib's AprilTagDetector, the same detector PhotonVision runs, with the
same knobs: decimate -> quadDecimate, blur -> quadSigma, threads -> numThreads,
refineEdges -> refineEdges, decisionMargin -> drop detections below that margin. numIterations only matters for 3D pose,
which test mode doesn't compute (no camera calibration), so it is accepted but has no effect.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from robotpy_apriltag import AprilTagDetector

CAMERA_KEYS = ("cameraExposureRaw", "cameraGain", "cameraBrightness", "cameraAutoWhiteBalance",
               "cameraWhiteBalanceTemp", "cameraAutoExposure")  # auto-exposure applied last
ASSUMED_HFOV_DEG = 70.0


@dataclass
class LatestResult:
    sequence_id: int = 0
    fps: float = 0.0
    latency_ms: float = 0.0
    targets: list[dict[str, Any]] = field(default_factory=list)


class VisionLoop:
    def __init__(self, source, settings: dict[str, Any], lock: threading.Lock):
        self.source = source
        self.settings = settings  # shared with the server; read under lock
        self.lock = lock
        self.result = LatestResult()
        self.raw_frame: np.ndarray | None = None
        self.annotated: np.ndarray | None = None
        self._applied: dict[str, Any] = {}
        self._detector: Detector | None = None
        self._detector_key: tuple | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="vision-loop", daemon=True)
        self.error: str | None = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    def _apply_camera_settings(self, s: dict[str, Any]) -> None:
        changed = [k for k in CAMERA_KEYS if k in s and self._applied.get(k) != s[k]]
        for k in changed:
            self.source.apply(k, s[k])
            self._applied[k] = s[k]

    def _get_detector(self, s: dict[str, Any]) -> AprilTagDetector:
        key = (int(s.get("threads", 4)), int(s.get("decimate", 1)), float(s.get("blur", 0.0)),
               bool(s.get("refineEdges", True)), s.get("tagFamily", 0))
        if key != self._detector_key:
            threads, dec, blur, refine, fam = key
            det = AprilTagDetector()
            det.addFamily("tag16h5" if fam == 1 else "tag36h11", int(s.get("hammingDist", 0)))
            cfg = det.getConfig()
            cfg.numThreads = max(1, threads)
            cfg.quadDecimate = max(1.0, float(dec))
            cfg.quadSigma = max(0.0, blur)
            cfg.refineEdges = refine
            cfg.decodeSharpening = 0.25
            det.setConfig(cfg)
            self._detector, self._detector_key = det, key
        return self._detector

    def _run(self) -> None:
        fps_ema, last_t, seq = 0.0, None, 0
        try:
            while not self._stop.is_set():
                with self.lock:
                    s = dict(self.settings)
                self._apply_camera_settings(s)
                ok, frame = self.source.read()
                t_cap = time.perf_counter()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                det = self._get_detector(s)
                dets = det.detect(gray)
                margin = float(s.get("decisionMargin", 0))
                max_ham = int(s.get("hammingDist", 0))
                h, w = gray.shape
                f = (w / 2) / math.tan(math.radians(ASSUMED_HFOV_DEG / 2))
                targets = []
                ann = frame.copy()
                for d in dets:
                    dm = d.getDecisionMargin()
                    if dm < margin or d.getHamming() > max_ham:
                        continue
                    c = d.getCenter()
                    cx, cy = c.x, c.y
                    corners = np.array(d.getCorners((0.0,) * 8), np.float32).reshape(4, 2)
                    area = abs(cv2.contourArea(corners)) / (w * h) * 100.0
                    targets.append({
                        "fiducialId": int(d.getId()),
                        "yaw": math.degrees(math.atan((cx - w / 2) / f)),
                        "pitch": -math.degrees(math.atan((cy - h / 2) / f)),
                        "area": area, "skew": 0.0, "ambiguity": -1.0,
                        "decisionMargin": float(dm),
                    })
                    cv2.polylines(ann, [corners.astype(np.int32)], True, (0, 255, 0), 2)
                    cv2.putText(ann, f"{d.getId()} m{dm:.0f}", (int(cx), int(cy)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                t_done = time.perf_counter()
                if last_t is not None:
                    inst = 1.0 / max(t_done - last_t, 1e-6)
                    fps_ema = inst if fps_ema == 0 else 0.8 * fps_ema + 0.2 * inst
                last_t = t_done
                seq += 1
                cv2.putText(ann, f"{fps_ema:.0f} fps", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                self.raw_frame, self.annotated = frame, ann
                self.result = LatestResult(seq, fps_ema, (t_done - t_cap) * 1000.0, targets)
        except Exception as e:  # surface to the server log instead of dying silently
            self.error = f"{type(e).__name__}: {e}"
            raise
