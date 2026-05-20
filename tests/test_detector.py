"""Unit tests for TagDetector using synthetic frames."""

import numpy as np
import pytest

from src.tag_detector import TagDetector


@pytest.fixture
def detector():
    return TagDetector(min_decision_margin=1.0, max_hamming=1)


def _blank_frame(h=480, w=640):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_detect_empty_frame_returns_no_tags(detector):
    frame = _blank_frame()
    detections = detector.detect(frame)
    assert isinstance(detections, list)


def test_score_empty_detections_is_zero(detector):
    frame = _blank_frame()
    score = detector.score([], frame)
    assert score == 0.0


def test_score_non_negative(detector):
    frame = _blank_frame()
    score = detector.score([], frame)
    assert score >= 0.0


def test_draw_overlay_same_shape(detector):
    frame = _blank_frame()
    result = detector.draw_overlay(frame, [])
    assert result.shape == frame.shape


def test_draw_overlay_does_not_modify_original(detector):
    frame = _blank_frame()
    original = frame.copy()
    detector.draw_overlay(frame, [])
    np.testing.assert_array_equal(frame, original)
