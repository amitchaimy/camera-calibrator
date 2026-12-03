"""Frame sources for test mode: a real USB webcam (OpenCV) or a synthetic camera.

Both expose the same small interface, used only from the capture thread:
    open(), read() -> (ok, bgr_frame), close()
    apply(key, value) for camera settings (PhotonVision key names)
    info: dict with exposure range, gain support, video mode

Webcam setting semantics mirror PhotonVision's USB cameras:
  * exposure "raw" units = 100 us (like V4L2's exposure_time_absolute). On Windows DirectShow,
    exposure is set in whole powers of two seconds, so only ~13 distinct exposures exist.
  * gain: the 0-100 value is written raw to the driver (just like PhotonVision on USB), so the
    useful range is whatever the webcam supports - exactly what `probe` is meant to discover.
  * brightness: 0-100 percent, mapped onto the driver's brightness range.
"""

from __future__ import annotations

import math
import sys
import time
from typing import Any

import cv2
import numpy as np


class WebcamSource:
    def __init__(self, index: int = 0, width: int | None = None, height: int | None = None,
                 fps: int | None = None):
        self.index, self.req = index, (width, height, fps)
        self.cap: cv2.VideoCapture | None = None
        self.info: dict[str, Any] = {}
        if sys.platform.startswith("win"):
            self.backend, self.ae_auto, self.ae_manual = cv2.CAP_DSHOW, 0.75, 0.25
        elif sys.platform.startswith("linux"):
            self.backend, self.ae_auto, self.ae_manual = cv2.CAP_V4L2, 3, 1
        else:
            self.backend, self.ae_auto, self.ae_manual = cv2.CAP_ANY, 0.75, 0.25

    def open(self) -> None:
        cap = cv2.VideoCapture(self.index, self.backend)
        if not cap.isOpened():
            raise RuntimeError(f"could not open USB camera #{self.index}")
        w, h, fps = self.req
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if w and h:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"USB camera #{self.index} opened but returned no frame")
        self.cap = cap
        b_lo, b_hi = self._probe_range(cv2.CAP_PROP_BRIGHTNESS, (0.0, 255.0))
        gain_ok = cap.set(cv2.CAP_PROP_GAIN, cap.get(cv2.CAP_PROP_GAIN))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:  # driver doesn't report it: measure
            t, n = time.perf_counter(), 0
            while n < 15 and cap.read()[0]:
                n += 1
            fps = n / max(time.perf_counter() - t, 1e-3)
        self.info = {
            "width": frame.shape[1], "height": frame.shape[0],
            "fps": max(1, int(round(fps))),
            "brightness_range": (b_lo, b_hi),
            "gain_supported": bool(gain_ok),
            "gain_now": int(max(0, min(100, cap.get(cv2.CAP_PROP_GAIN)))) if gain_ok else -1,
            "exposure_min": 1.0, "exposure_max": 5000.0,
            "backend": cap.getBackendName(),
        }

    def _probe_range(self, prop: int, fallback: tuple[float, float]) -> tuple[float, float]:
        """Set extremes and read back the clamped value; restore afterwards."""
        cap = self.cap
        orig = cap.get(prop)
        cap.set(prop, -100000)
        lo = cap.get(prop)
        cap.set(prop, 100000)
        hi = cap.get(prop)
        cap.set(prop, orig)
        if lo >= hi or hi >= 100000 or lo <= -100000:
            return fallback
        return lo, hi

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.cap.read() if self.cap else (False, None)

    def apply(self, key: str, value: Any) -> None:
        cap = self.cap
        if cap is None:
            return
        if key == "cameraAutoExposure":
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, self.ae_auto if value else self.ae_manual)
        elif key == "cameraExposureRaw":
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, self.ae_manual)
            raw = max(1.0, float(value))
            if self.backend == cv2.CAP_DSHOW:  # DirectShow: log2(seconds), integer steps
                cap.set(cv2.CAP_PROP_EXPOSURE, max(-13, min(-1, round(math.log2(raw * 1e-4)))))
            else:  # V4L2: exposure_time_absolute in 100 us units
                cap.set(cv2.CAP_PROP_EXPOSURE, raw)
        elif key == "cameraGain" and value >= 0:
            cap.set(cv2.CAP_PROP_GAIN, int(value))  # raw, like PhotonVision on USB
        elif key == "cameraBrightness":
            lo, hi = self.info["brightness_range"]
            cap.set(cv2.CAP_PROP_BRIGHTNESS, lo + (hi - lo) * float(value) / 100.0)
        elif key == "cameraAutoWhiteBalance":
            cap.set(cv2.CAP_PROP_AUTO_WB, 1 if value else 0)
        elif key == "cameraWhiteBalanceTemp":
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, float(value))

    def close(self) -> None:
        if self.cap:
            self.cap.release()
            self.cap = None


class SyntheticSource:
    """A fake camera that renders real AprilTags (36h11 ids 7 = near, 3 = far) whose brightness
    and noise respond to exposure/gain like a sensor with a real gain range of 16..80.
    Lets you try test mode (and lets tests run) without any webcam."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 60, seed: int = 0):
        self.w, self.h, self.fps = width, height, fps
        self.rng = np.random.default_rng(seed)
        self.s = {"cameraExposureRaw": 20.0, "cameraGain": 30, "cameraBrightness": 50,
                  "cameraAutoExposure": True}
        self.info = {"width": width, "height": height, "fps": fps, "brightness_range": (0, 100),
                     "gain_supported": True, "gain_now": 30, "exposure_min": 1.0,
                     "exposure_max": 5000.0, "backend": "synthetic"}
        self._last = 0.0
        self.scene = self._render_scene()

    def _render_scene(self) -> np.ndarray:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        scene = np.full((self.h, self.w), 0.75, np.float32)  # reflectance 0-1
        for tag_id, size, (x, y) in ((7, self.h // 2, (self.w // 8, self.h // 4)),
                                     (3, self.h // 10, (int(self.w * 0.7), self.h // 2))):
            m = cv2.aruco.generateImageMarker(d, tag_id, size).astype(np.float32) / 255.0
            pad = max(2, size // 8)
            scene[y - pad:y + size + pad, x - pad:x + size + pad] = 1.0  # white quiet zone
            scene[y:y + size, x:x + size] = 0.05 + 0.9 * m
        return scene

    def open(self) -> None:
        pass

    def apply(self, key: str, value: Any) -> None:
        self.s[key] = value

    def read(self) -> tuple[bool, np.ndarray]:
        exp = 20.0 if self.s["cameraAutoExposure"] else float(self.s["cameraExposureRaw"])
        frame_t = max(1.0 / self.fps, exp * 1e-4)  # long exposure caps the frame rate
        wait = self._last + frame_t - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        self._last = time.perf_counter()
        g = min(max(int(self.s["cameraGain"]), 16), 80) / 16.0
        level = 255.0 * self.scene * min(exp / 40.0, 50.0) * g / 2.0 + (self.s["cameraBrightness"] - 50) * 0.8
        noise = self.rng.normal(0.0, 1.5 * g, level.shape)
        img = np.clip(level + noise, 0, 255).astype(np.uint8)
        return True, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def close(self) -> None:
        pass
