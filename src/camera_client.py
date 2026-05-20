"""Camera client implementations: PhotonVision (network) and Webcam (local)."""

from __future__ import annotations

import time
import threading
import logging
from abc import ABC, abstractmethod

import cv2
import numpy as np
import requests

logger = logging.getLogger(__name__)


class CameraClientBase(ABC):
    @abstractmethod
    def connect(self, **kwargs) -> bool: ...

    @abstractmethod
    def get_frame(self) -> np.ndarray | None: ...

    @abstractmethod
    def set_params(self, exposure: float, brightness: float, gain: float) -> bool: ...

    @abstractmethod
    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# PhotonVision client
# ---------------------------------------------------------------------------

class PhotonVisionClient(CameraClientBase):
    def __init__(self, settle_ms: float = 150):
        self._base_url: str = ""
        self._camera_index: int = 0
        self._stream_cap: cv2.VideoCapture | None = None
        self._settle_ms = settle_ms
        self._lock = threading.Lock()
        self._version: str = ""

    def connect(self, ip: str, port: int = 5800, camera_index: int = 0) -> bool:
        self._base_url = f"http://{ip}:{port}"
        self._camera_index = camera_index
        try:
            resp = requests.get(f"{self._base_url}/api/version", timeout=3)
            resp.raise_for_status()
            self._version = resp.json().get("version", "unknown")
            logger.info("Connected to PhotonVision %s at %s", self._version, self._base_url)
        except Exception as exc:
            logger.error("Cannot reach PhotonVision: %s", exc)
            return False

        stream_url = f"{self._base_url}/camera/{camera_index}/stream"
        self._stream_cap = cv2.VideoCapture(stream_url)
        if not self._stream_cap.isOpened():
            logger.error("Failed to open MJPEG stream at %s", stream_url)
            return False
        return True

    def list_cameras(self) -> list[str]:
        try:
            resp = requests.get(f"{self._base_url}/api/cameras", timeout=3)
            resp.raise_for_status()
            cameras = resp.json()
            return [c.get("nickname", f"Camera {i}") for i, c in enumerate(cameras)]
        except Exception as exc:
            logger.warning("Could not list cameras: %s", exc)
            return []

    def get_frame(self) -> np.ndarray | None:
        if self._stream_cap is None:
            return None
        with self._lock:
            ret, frame = self._stream_cap.read()
        if not ret:
            logger.warning("Failed to read frame from stream")
            return None
        return frame

    def set_params(self, exposure: float, brightness: float, gain: float) -> bool:
        payload = {
            "cameraIndex": self._camera_index,
            "exposure": int(exposure),
            "brightness": int(brightness),
            "gain": int(gain),
        }
        try:
            resp = requests.post(
                f"{self._base_url}/api/settings/camera",
                json=payload,
                timeout=3,
            )
            resp.raise_for_status()
        except Exception as exc:
            logger.warning("set_params failed: %s", exc)
            return False
        time.sleep(self._settle_ms / 1000.0)
        return True

    def close(self) -> None:
        if self._stream_cap is not None:
            self._stream_cap.release()
            self._stream_cap = None


# ---------------------------------------------------------------------------
# Local webcam client (Test Mode)
# ---------------------------------------------------------------------------

class WebcamClient(CameraClientBase):
    def __init__(self, settle_ms: float = 150):
        self._cap: cv2.VideoCapture | None = None
        self._settle_ms = settle_ms
        self._supported: dict[str, bool] = {}

    def connect(self, index: int = 0) -> bool:
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            logger.error("Could not open webcam index %d", index)
            return False

        # Disable auto-exposure so manual control takes effect (Linux v4l2)
        self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

        # Probe which properties the driver supports
        self._supported = {
            "exposure": self._cap.set(cv2.CAP_PROP_EXPOSURE, self._cap.get(cv2.CAP_PROP_EXPOSURE)),
            "brightness": self._cap.set(cv2.CAP_PROP_BRIGHTNESS, self._cap.get(cv2.CAP_PROP_BRIGHTNESS)),
            "gain": self._cap.set(cv2.CAP_PROP_GAIN, self._cap.get(cv2.CAP_PROP_GAIN)),
        }
        logger.info("Webcam opened. Supported controls: %s", self._supported)
        return True

    def get_frame(self) -> np.ndarray | None:
        if self._cap is None:
            return None
        ret, frame = self._cap.read()
        return frame if ret else None

    def set_params(self, exposure: float, brightness: float, gain: float) -> bool:
        if self._cap is None:
            return False
        if self._supported.get("exposure"):
            self._cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        if self._supported.get("brightness"):
            self._cap.set(cv2.CAP_PROP_BRIGHTNESS, brightness)
        if self._supported.get("gain"):
            self._cap.set(cv2.CAP_PROP_GAIN, gain)
        time.sleep(self._settle_ms / 1000.0)
        return True

    def unsupported_controls(self) -> list[str]:
        return [k for k, v in self._supported.items() if not v]

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
