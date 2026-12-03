import json

import pytest

from calibrator.scoring import Constraints, evaluate
from calibrator.errors import CalibrationError
from calibrator.search import SearchConfig, log_space, run_calibrate
from calibrator.trial import TrialResult

from .fake_pv import FakePV, simulated_mean

FAST = dict(settle_s=0.05, duration_s=0.4)


def _trial(**kw) -> TrialResult:
    base = dict(settings={"cameraExposureRaw": 10.0}, changed={}, label="t", samples=10,
                fps_mean=100, fps_min=99, latency_mean_ms=12, latency_p95_ms=13,
                sample_tags=[[3, 7]] * 10, yaw_jitter_deg=0.05, pitch_jitter_deg=0.05, ambiguity_mean=0.05)
    base.update(kw)
    return TrialResult(**base)


def test_scoring_constraints():
    c = Constraints(target_fps=100, exposure_min=1, exposure_max=5000)
    good = evaluate(_trial(), {3, 7}, c)
    slow = evaluate(_trial(fps_mean=60), {3, 7}, c)
    missed = evaluate(_trial(sample_tags=[[7]] * 10), {3, 7}, c)
    laggy = evaluate(_trial(latency_p95_ms=45), {3, 7}, c)
    assert good.feasible and not slow.feasible and not missed.feasible and not laggy.feasible
    assert good.score > slow.score and good.score > missed.score
    noisy = evaluate(_trial(yaw_jitter_deg=0.4, pitch_jitter_deg=0.4), {3, 7}, c)
    assert noisy.feasible and good.score > noisy.score
    fp = evaluate(_trial(sample_tags=[[3, 7, 99]] * 10), {3, 7}, c)
    assert good.score > fp.score


def test_log_space():
    pts = log_space(1, 10000, 5)
    assert [round(p) for p in pts] == [1, 10, 100, 1000, 10000]


async def test_calibrate_suggest_only_restores(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    logs = []
    async with FakePV(result_hz=50) as pv:
        rc = await run_calibrate("127.0.0.1", pv.port, None, SearchConfig(**FAST), apply=False, log=logs.append)
        final_state = dict(pv.cam()["currentPipelineSettings"])
    text = "\n".join(logs)
    assert rc == 0, text
    # nothing kept
    assert (final_state["decimate"], final_state["cameraGain"], final_state["cameraAutoExposure"]) == (2, 75, True)
    data = json.loads((tmp_path / "results" / "127_0_0_1_front_calibration.json").read_text())
    rec = data["recommended"]
    assert data["final"]["feasible"], data["final"]["violations"]
    assert rec["decimate"] == 2          # 1 too slow, >=3 loses the far tag
    assert rec["threads"] >= 4
    assert rec["cameraAutoExposure"] is False
    assert 60 <= simulated_mean(rec) <= 200   # image in the range where both tags are found
    assert rec["cameraExposureRaw"] <= 111    # exposure doesn't cap FPS below 90
    assert data["expectedTags"] == [3, 7]
    assert "Recommended settings" in text and "-> " in text


async def test_calibrate_apply_keeps_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    async with FakePV(result_hz=50) as pv:
        cfg = SearchConfig(**FAST, expected_tags={3, 7})
        rc = await run_calibrate("127.0.0.1", pv.port, "front", cfg, apply=True, log=lambda *_: None)
        state = dict(pv.cam()["currentPipelineSettings"])
    assert rc == 0
    rec = json.loads((tmp_path / "results" / "127_0_0_1_front_calibration.json").read_text())["recommended"]
    for k, v in rec.items():
        assert state[k] == pytest.approx(v), k
    assert state["decisionMargin"] >= 15  # low margin causes false-positive tag 99 in the sim
    assert pv.rejected == []


async def test_calibrate_no_tags_aborts_and_restores(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    async with FakePV(result_hz=50) as pv:
        pv.cam()["currentPipelineSettings"]["decimate"] = 8  # a non-default value that must survive
        import tests.fake_pv as fp
        monkeypatch.setattr(fp, "simulate_result", lambda cam, rng: {"fps": 100.0, "latency": 10.0, "targets": []})
        with pytest.raises(CalibrationError, match="No AprilTags"):
            await run_calibrate("127.0.0.1", pv.port, None, SearchConfig(**FAST), apply=False, log=lambda *_: None)
        assert pv.cam()["currentPipelineSettings"]["cameraAutoExposure"] is True
        assert pv.cam()["currentPipelineSettings"]["decimate"] == 8


async def test_calibrate_detects_ignored_camera_settings(tmp_path, monkeypatch):
    """Like many laptop webcams: exposure/gain/brightness accepted but the image never changes."""
    monkeypatch.chdir(tmp_path)
    import tests.fake_pv as fp
    monkeypatch.setattr(fp, "simulated_mean", lambda ps: 100.0)
    logs = []
    async with FakePV(result_hz=50) as pv:
        rc = await run_calibrate("127.0.0.1", pv.port, None, SearchConfig(**FAST), apply=False, log=logs.append)
    text = "\n".join(logs)
    assert rc == 0, text
    assert "cameraExposureRaw has NO effect" in text and "camera ignored: " in text
    rec = json.loads((tmp_path / "results" / "127_0_0_1_front_calibration.json").read_text())["recommended"]
    assert rec["cameraExposureRaw"] == 20.0 and rec["cameraGain"] == 75 and rec["cameraBrightness"] == 50
