"""AprilTag detection and scoring.

Uses pupil-apriltags (C-backed) when available, falls back to OpenCV ArUco.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Try fast native detector first
try:
    import apriltag as _apriltag_lib
    _USE_PUPIL = True
    logger.info("Using pupil-apriltags detector")
except ImportError:
    _USE_PUPIL = False
    logger.info("pupil-apriltags not available, falling back to cv2.aruco")


class Detection(NamedTuple):
    tag_id: int
    corners: np.ndarray          # (4, 2) float32
    hamming: int
    decision_margin: float
    pose_R: np.ndarray | None    # (3, 3) rotation matrix
    pose_t: np.ndarray | None    # (3,) translation vector


class TagDetector:
    def __init__(
        self,
        tag_family: str = "tag36h11",
        min_decision_margin: float = 30.0,
        max_hamming: int = 0,
        weights: dict | None = None,
    ):
        self._min_margin = min_decision_margin
        self._max_hamming = max_hamming
        self._w = weights or {"w1": 10.0, "w2": 2.0, "w3": 1.5, "w4": 0.5}

        if _USE_PUPIL:
            opts = _apriltag_lib.DetectorOptions(families=tag_family, nthreads=2)
            self._detector = _apriltag_lib.Detector(opts)
        else:
            aruco_dict_id = cv2.aruco.DICT_APRILTAG_36h11
            self._aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_id)
            self._aruco_params = cv2.aruco.DetectorParameters()
            self._aruco_detector = cv2.aruco.ArucoDetector(self._aruco_dict, self._aruco_params)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if _USE_PUPIL:
            return self._detect_pupil(gray)
        return self._detect_aruco(gray)

    def score(self, detections: list[Detection], frame: np.ndarray) -> float:
        if not detections:
            return 0.0
        h, w = frame.shape[:2]
        frame_area = h * w

        num_tags = len(detections)
        sharpness_vals = [self._corner_sharpness(frame, d.corners) for d in detections]
        mean_sharpness = float(np.mean(sharpness_vals))
        tag_areas = [self._tag_area(d.corners) for d in detections]
        min_area_frac = min(tag_areas) / frame_area if frame_area > 0 else 0.0

        w1, w2, w3, w4 = (
            self._w["w1"],
            self._w["w2"],
            self._w["w3"],
            self._w["w4"],
        )
        s = (
            w1 * num_tags
            + w2 * mean_sharpness
            + w4 * min_area_frac
        )
        return max(0.0, s)

    def draw_overlay(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        out = frame.copy()
        for det in detections:
            pts = det.corners.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            cx, cy = det.corners.mean(axis=0).astype(int)
            cv2.putText(
                out,
                f"ID {det.tag_id}",
                (cx - 15, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
        return out

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _detect_pupil(self, gray: np.ndarray) -> list[Detection]:
        raw = self._detector.detect(gray)
        detections = []
        for r in raw:
            if r.hamming > self._max_hamming:
                continue
            if r.decision_margin < self._min_margin:
                continue
            corners = np.array(r.corners, dtype=np.float32)
            detections.append(
                Detection(
                    tag_id=r.tag_id,
                    corners=corners,
                    hamming=r.hamming,
                    decision_margin=r.decision_margin,
                    pose_R=None,
                    pose_t=None,
                )
            )
        return detections

    def _detect_aruco(self, gray: np.ndarray) -> list[Detection]:
        corners_list, ids, _ = self._aruco_detector.detectMarkers(gray)
        if ids is None:
            return []
        detections = []
        for corners, tag_id in zip(corners_list, ids.flatten()):
            c = corners.reshape(4, 2).astype(np.float32)
            detections.append(
                Detection(
                    tag_id=int(tag_id),
                    corners=c,
                    hamming=0,
                    decision_margin=float(self._min_margin),
                    pose_R=None,
                    pose_t=None,
                )
            )
        return detections

    @staticmethod
    def _corner_sharpness(frame: np.ndarray, corners: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        x0, y0 = corners.min(axis=0).astype(int)
        x1, y1 = corners.max(axis=0).astype(int)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(gray.shape[1] - 1, x1), min(gray.shape[0] - 1, y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        roi = lap[y0:y1, x0:x1]
        return float(roi.var())

    @staticmethod
    def _tag_area(corners: np.ndarray) -> float:
        x = corners[:, 0]
        y = corners[:, 1]
        return 0.5 * abs(
            np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))
        )
