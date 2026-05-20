"""Bayesian Optimization calibration loop."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np
from scipy.optimize import minimize
from skopt import Optimizer as SkOptimizer
from skopt.space import Real

from .camera_client import CameraClientBase
from .tag_detector import TagDetector

logger = logging.getLogger(__name__)

ParamTuple = tuple[float, float, float]  # (exposure, brightness, gain)
StepCallback = Callable[[int, ParamTuple, float, np.ndarray | None], None]


def latin_hypercube_samples(n: int, bounds: list[tuple[float, float]]) -> list[ParamTuple]:
    """Generate n LHS samples spread evenly across the parameter space."""
    ndim = len(bounds)
    cuts = np.linspace(0, 1, n + 1)
    result = []
    for _ in range(n):
        sample = []
        for lo, hi in bounds:
            val = np.random.uniform(cuts[_], cuts[_ + 1]) * (hi - lo) + lo
            sample.append(float(val))
        result.append(tuple(sample))  # type: ignore[arg-type]
    # Shuffle each dimension independently (LHS property)
    arr = np.array(result)
    for col in range(ndim):
        np.random.shuffle(arr[:, col])
    return [tuple(row) for row in arr]  # type: ignore[misc]


class CalibrationOptimizer:
    def __init__(self, config: dict):
        opt_cfg = config.get("optimization", {})
        bounds_cfg = config.get("parameter_bounds", {})

        self._max_iters: int = opt_cfg.get("max_iterations", 60)
        self._warmup: int = opt_cfg.get("warmup_samples", 10)
        self._settle_ms: float = opt_cfg.get("settle_delay_ms", 150)
        self._conv_thresh: float = opt_cfg.get("convergence_threshold", 0.005)
        self._conv_window: int = opt_cfg.get("convergence_window", 8)
        self._refine_iters: int = opt_cfg.get("refinement_iterations", 15)
        self._verify_repeats: int = opt_cfg.get("verification_repeats", 3)

        self._bounds: list[tuple[float, float]] = [
            (bounds_cfg.get("exposure", {}).get("min", 1),
             bounds_cfg.get("exposure", {}).get("max", 33)),
            (bounds_cfg.get("brightness", {}).get("min", 0),
             bounds_cfg.get("brightness", {}).get("max", 100)),
            (bounds_cfg.get("gain", {}).get("min", 0),
             bounds_cfg.get("gain", {}).get("max", 100)),
        ]

        self._history: list[tuple[ParamTuple, float]] = []
        self._best_params: ParamTuple = (7.0, 40.0, 50.0)
        self._best_score: float = -1.0
        self._stop_flag = threading.Event()

        self._skopt = SkOptimizer(
            dimensions=[Real(lo, hi) for lo, hi in self._bounds],
            base_estimator="GP",
            acq_func="UCB",
            acq_optimizer="sampling",
            acq_func_kwargs={"kappa": opt_cfg.get("ucb_kappa", 2.576)},
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        camera: CameraClientBase,
        detector: TagDetector,
        callback: StepCallback | None = None,
    ) -> ParamTuple:
        self._stop_flag.clear()

        # Phase 1: Latin Hypercube warm-up
        logger.info("Phase 1: LHS warm-up (%d samples)", self._warmup)
        lhs_samples = latin_hypercube_samples(self._warmup, self._bounds)
        for i, params in enumerate(lhs_samples):
            if self._stop_flag.is_set():
                break
            score, frame = self._evaluate(camera, detector, params)
            self._register(params, score)
            if callback:
                callback(i, params, score, frame)

        # Phase 2: Bayesian Optimization
        bo_start = self._warmup
        bo_end = self._max_iters - self._refine_iters - self._verify_repeats * 3
        logger.info("Phase 2: Bayesian Optimization (iters %d–%d)", bo_start, bo_end)
        no_improve = 0
        prev_best = self._best_score
        for i in range(bo_start, bo_end):
            if self._stop_flag.is_set():
                break
            params = tuple(self._skopt.ask())  # type: ignore[arg-type]
            params = self._clip(params)
            score, frame = self._evaluate(camera, detector, params)
            self._register(params, score)
            if callback:
                callback(i, params, score, frame)

            if self._best_score - prev_best < self._conv_thresh * abs(prev_best + 1e-6):
                no_improve += 1
            else:
                no_improve = 0
                prev_best = self._best_score
            if no_improve >= self._conv_window:
                logger.info("Converged after %d BO iterations", i - bo_start + 1)
                break

        # Phase 3: Nelder-Mead refinement
        logger.info("Phase 3: Nelder-Mead refinement around best point")
        iter_ref = [bo_end]

        def neg_score(p: np.ndarray) -> float:
            params = self._clip(tuple(p))  # type: ignore[arg-type]
            score, frame = self._evaluate(camera, detector, params)
            self._register(params, score)
            if callback:
                callback(iter_ref[0], params, score, frame)
            iter_ref[0] += 1
            return -score

        minimize(
            neg_score,
            x0=np.array(self._best_params),
            method="Nelder-Mead",
            bounds=self._bounds,
            options={"maxiter": self._refine_iters, "xatol": 0.5, "fatol": 0.1},
        )

        # Phase 4: Verify top-3 candidates
        logger.info("Phase 4: Verification of top-3 candidates")
        top3 = sorted(self._history, key=lambda x: x[1], reverse=True)[:3]
        verified: list[tuple[float, ParamTuple]] = []
        for params, _ in top3:
            scores = []
            for _ in range(self._verify_repeats):
                if self._stop_flag.is_set():
                    break
                s, _ = self._evaluate(camera, detector, params)
                scores.append(s)
            verified.append((float(np.mean(scores)), params))

        best_verified = max(verified, key=lambda x: x[0])
        self._best_score = best_verified[0]
        self._best_params = best_verified[1]
        logger.info(
            "Calibration complete. Best: exp=%.1f bright=%.1f gain=%.1f score=%.2f",
            *self._best_params,
            self._best_score,
        )
        return self._best_params

    def best_params(self) -> tuple[float, float, float, float]:
        exp, bright, gain = self._best_params
        return exp, bright, gain, self._best_score

    def score_history(self) -> list[float]:
        return [s for _, s in self._history]

    def stop(self) -> None:
        self._stop_flag.set()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        camera: CameraClientBase,
        detector: TagDetector,
        params: ParamTuple,
    ) -> tuple[float, np.ndarray | None]:
        camera.set_params(*params)
        frame = camera.get_frame()
        if frame is None:
            return 0.0, None
        detections = detector.detect(frame)
        score = detector.score(detections, frame)
        return score, frame

    def _register(self, params: ParamTuple, score: float) -> None:
        self._history.append((params, score))
        self._skopt.tell(list(params), -score)
        if score > self._best_score:
            self._best_score = score
            self._best_params = params

    def _clip(self, params: ParamTuple) -> ParamTuple:
        return tuple(
            float(np.clip(v, lo, hi))
            for v, (lo, hi) in zip(params, self._bounds)
        )  # type: ignore[return-value]
