"""Unit tests for CalibrationOptimizer using a mock camera and known score function."""

import numpy as np
import pytest

from src.optimizer import CalibrationOptimizer, latin_hypercube_samples
from src.tag_detector import TagDetector


# ---------------------------------------------------------------------------
# Mock camera
# ---------------------------------------------------------------------------

class MockCamera:
    def __init__(self):
        self.last_params = (7.0, 40.0, 50.0)

    def connect(self, **_):
        return True

    def get_frame(self):
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def set_params(self, exp, bright, gain):
        self.last_params = (exp, bright, gain)
        return True

    def close(self):
        pass


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

_FAST_CONFIG = {
    "optimization": {
        "max_iterations": 20,
        "warmup_samples": 5,
        "settle_delay_ms": 0,
        "convergence_threshold": 0.005,
        "convergence_window": 4,
        "refinement_iterations": 3,
        "verification_repeats": 1,
        "ucb_kappa": 2.576,
    },
    "parameter_bounds": {
        "exposure": {"min": 1, "max": 33},
        "brightness": {"min": 0, "max": 100},
        "gain": {"min": 0, "max": 100},
    },
    "detection": {
        "tag_family": "tag36h11",
        "min_decision_margin": 30,
        "max_hamming": 0,
    },
    "score_weights": {"w1": 10.0, "w2": 2.0, "w3": 1.5, "w4": 0.5},
}


def test_lhs_shape():
    bounds = [(1, 33), (0, 100), (0, 100)]
    samples = latin_hypercube_samples(10, bounds)
    assert len(samples) == 10
    for s in samples:
        assert len(s) == 3


def test_lhs_within_bounds():
    bounds = [(1, 33), (0, 100), (0, 100)]
    for s in latin_hypercube_samples(20, bounds):
        for val, (lo, hi) in zip(s, bounds):
            assert lo <= val <= hi


def test_optimizer_runs_and_returns_params():
    camera = MockCamera()
    detector = TagDetector(
        min_decision_margin=_FAST_CONFIG["detection"]["min_decision_margin"],
        max_hamming=_FAST_CONFIG["detection"]["max_hamming"],
        weights=_FAST_CONFIG["score_weights"],
    )
    opt = CalibrationOptimizer(_FAST_CONFIG)
    best = opt.run(camera, detector)
    assert len(best) == 3


def test_optimizer_history_grows():
    camera = MockCamera()
    detector = TagDetector(
        min_decision_margin=1, max_hamming=1, weights=_FAST_CONFIG["score_weights"]
    )
    opt = CalibrationOptimizer(_FAST_CONFIG)
    opt.run(camera, detector)
    assert len(opt.score_history()) > 0


def test_best_params_returns_four_tuple():
    camera = MockCamera()
    detector = TagDetector(
        min_decision_margin=1, max_hamming=1, weights=_FAST_CONFIG["score_weights"]
    )
    opt = CalibrationOptimizer(_FAST_CONFIG)
    opt.run(camera, detector)
    result = opt.best_params()
    assert len(result) == 4
