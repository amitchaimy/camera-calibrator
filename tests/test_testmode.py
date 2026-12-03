import asyncio
import json

import pytest

pytest.importorskip("cv2")
pytest.importorskip("robotpy_apriltag")

from calibrator.pv_client import PhotonVisionClient  # noqa: E402
from calibrator.search import SearchConfig, run_calibrate  # noqa: E402
from calibrator.stream import measure_image  # noqa: E402
from calibrator.testmode.camera import SyntheticSource  # noqa: E402
from calibrator.testmode.server import TestModeServer  # noqa: E402


async def _start():
    srv = TestModeServer(SyntheticSource(), nickname="synthetic", ws_port=0, raw_port=0, out_port=0,
                         host="127.0.0.1", log=lambda *_: None)
    ready = asyncio.Event()
    task = asyncio.create_task(srv.serve(ready))
    await asyncio.wait_for(ready.wait(), 10)
    return srv, task


async def test_testmode_detects_real_apriltags():
    srv, task = await _start()
    try:
        async with PhotonVisionClient("127.0.0.1", srv.ws_port) as c:
            await asyncio.sleep(1.5)
            cam = c.cameras["TestMode_USB_Camera"]
            assert cam["currentPipelineSettings"]["pipelineType"] == 2
            s = c.live_stats("TestMode_USB_Camera")
            assert s and s.tag_ids == [3, 7], s
            assert s.fps_mean > 5
            st = await measure_image("127.0.0.1", srv.raw_port, count=3)
            assert 20 < st.mean < 240
    finally:
        task.cancel()


async def test_testmode_rejects_wrong_types_like_photonvision():
    srv, task = await _start()
    try:
        srv._apply({"cameraUniqueName": "TestMode_USB_Camera", "cameraGain": 50.0, "decimate": 2})
        assert srv.settings["decimate"] == 2 and srv.settings["cameraGain"] != 50.0
    finally:
        task.cancel()


async def test_calibrate_against_testmode(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    srv, task = await _start()
    try:
        # loose FPS/latency limits: this runs on whatever laptop the tests run on
        cfg = SearchConfig(settle_s=0.3, duration_s=0.6, expected_tags={3, 7}, fps_ratio=0.5,
                           max_latency_ms=100)
        rc = await run_calibrate("127.0.0.1", srv.ws_port, None, cfg, apply=False, log=lambda *_: None)
        assert rc == 0
        data = json.loads((tmp_path / "results" / "127_0_0_1_synthetic_calibration.json").read_text())
        assert data["final"]["feasible"], data["final"]["violations"]
        assert data["recommended"]["decimate"] <= 3  # far tag (48 px) is lost at decimate 4
        assert srv.settings["cameraAutoExposure"] is True  # restored
    finally:
        task.cancel()
