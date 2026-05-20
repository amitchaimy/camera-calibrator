"""Unit tests for camera clients using mocked HTTP and webcam."""

import numpy as np
import pytest

from unittest.mock import MagicMock, patch


def test_photonvision_connect_success():
    from src.camera_client import PhotonVisionClient

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"version": "2025.1.0"}
    mock_resp.raise_for_status = MagicMock()

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True

    with patch("requests.get", return_value=mock_resp), \
         patch("cv2.VideoCapture", return_value=mock_cap):
        client = PhotonVisionClient(settle_ms=0)
        ok = client.connect(ip="10.0.0.11", port=5800)
        assert ok


def test_photonvision_connect_failure():
    from src.camera_client import PhotonVisionClient
    import requests

    with patch("requests.get", side_effect=requests.ConnectionError("timeout")):
        client = PhotonVisionClient(settle_ms=0)
        ok = client.connect(ip="10.0.0.11", port=5800)
        assert not ok


def test_photonvision_get_frame():
    from src.camera_client import PhotonVisionClient

    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"version": "2025.1.0"}
    mock_resp.raise_for_status = MagicMock()

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, fake_frame)

    with patch("requests.get", return_value=mock_resp), \
         patch("cv2.VideoCapture", return_value=mock_cap):
        client = PhotonVisionClient(settle_ms=0)
        client.connect(ip="10.0.0.11", port=5800)
        frame = client.get_frame()
        assert frame is not None
        assert frame.shape == (480, 640, 3)


def test_webcam_connect_failure():
    from src.camera_client import WebcamClient

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = False

    with patch("cv2.VideoCapture", return_value=mock_cap):
        client = WebcamClient(settle_ms=0)
        ok = client.connect(index=0)
        assert not ok


def test_webcam_get_frame_success():
    from src.camera_client import WebcamClient

    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, fake_frame)
    mock_cap.get.return_value = 0.0
    mock_cap.set.return_value = True

    with patch("cv2.VideoCapture", return_value=mock_cap):
        client = WebcamClient(settle_ms=0)
        client.connect(index=0)
        frame = client.get_frame()
        assert frame is not None
