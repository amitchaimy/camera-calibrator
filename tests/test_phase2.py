import asyncio
import json

import pytest

from calibrator.probe import ProbePoint, effective_range, run_probe
from calibrator.pv_client import PhotonVisionClient
from calibrator.safety import RestoreError, SettingsGuard, restore_from_backup
from calibrator.schema import coerce, ordered_batches
from calibrator.stream import measure_image

from .fake_pv import FakePV

NAME = "Arducam_OV9281_USB_Camera"


def test_coerce_matches_java_types():
    assert coerce("cameraGain", 50.0) == 50 and isinstance(coerce("cameraGain", 50.0), int)
    assert isinstance(coerce("cameraExposureRaw", 20), float)
    assert coerce("refineEdges", 0) is False
    with pytest.raises(KeyError):
        coerce("cameraVideoModeIndex", 1)  # resolution is never changed


def test_auto_exposure_sent_last():
    batches = ordered_batches({"cameraAutoExposure": True, "cameraExposureRaw": 10})
    assert list(batches[0]) == ["cameraExposureRaw"] and list(batches[1]) == ["cameraAutoExposure"]


def test_effective_range_dead_zones():
    pts = [ProbePoint(v, m, 0.2, 0, 0) for v, m in
           [(0, 30), (8, 30), (16, 30), (30, 55), (50, 90), (80, 140), (90, 140), (100, 140)]]
    assert effective_range(pts) == (True, 16, 80)
    flat = [ProbePoint(v, 50, 0.2, 0, 0) for v in (0, 50, 100)]
    assert effective_range(flat)[0] is False


async def test_writes_are_type_safe_and_tracked(tmp_path):
    async with FakePV() as pv:
        async with PhotonVisionClient("127.0.0.1", pv.port) as c:
            await c.set_pipeline_settings(NAME, cameraGain=40.0, cameraExposureRaw=12)
            await asyncio.sleep(0.2)
            assert pv.rejected == []
            assert pv.cam()["currentPipelineSettings"]["cameraGain"] == 40
            assert c.cameras[NAME]["currentPipelineSettings"]["cameraGain"] == 40  # cache updated
            fresh = await c.fetch_cameras()
            assert fresh[NAME]["currentPipelineSettings"]["cameraExposureRaw"] == 12.0


async def test_guard_backs_up_and_restores(tmp_path):
    async with FakePV() as pv:
        async with PhotonVisionClient("127.0.0.1", pv.port) as c:
            async with SettingsGuard(c, c.cameras[NAME], backup_dir=tmp_path, log=lambda *_: None) as g:
                await g.apply(cameraAutoExposure=False, cameraGain=10, decimate=3)
                await asyncio.sleep(0.1)
                assert pv.cam()["currentPipelineSettings"]["decimate"] == 3
                backup = json.loads(g.backup_path.read_text())
            ps = pv.cam()["currentPipelineSettings"]
            assert (ps["cameraGain"], ps["decimate"], ps["cameraAutoExposure"]) == (75, 2, True)
            assert backup["settings"]["cameraGain"] == 75 and backup["pipelineIndex"] == 0


async def test_guard_restores_on_exception(tmp_path):
    async with FakePV() as pv:
        async with PhotonVisionClient("127.0.0.1", pv.port) as c:
            with pytest.raises(ZeroDivisionError):
                async with SettingsGuard(c, c.cameras[NAME], backup_dir=tmp_path, log=lambda *_: None) as g:
                    await g.apply(cameraGain=5)
                    1 / 0
    assert pv.cam()["currentPipelineSettings"]["cameraGain"] == 75


async def test_guard_detects_pipeline_switch(tmp_path):
    async with FakePV() as pv:
        async with PhotonVisionClient("127.0.0.1", pv.port) as c:
            with pytest.raises(RestoreError):
                async with SettingsGuard(c, c.cameras[NAME], backup_dir=tmp_path, log=lambda *_: None) as g:
                    await g.apply(cameraGain=5)
                    pv.cam()["currentPipelineIndex"] = 1


async def test_restore_from_backup_file(tmp_path):
    async with FakePV() as pv:
        async with PhotonVisionClient("127.0.0.1", pv.port) as c:
            g = SettingsGuard(c, c.cameras[NAME], backup_dir=tmp_path, log=lambda *_: None)
            await g.__aenter__()
            await g.apply(cameraGain=3, threads=1)  # simulate a crash: no __aexit__
            await asyncio.sleep(0.1)
        assert pv.cam()["currentPipelineSettings"]["threads"] == 1
        rc = await restore_from_backup(g.backup_path, log=lambda *_: None)
    assert rc == 0
    assert pv.cam()["currentPipelineSettings"]["threads"] == 4


async def test_mjpeg_measurement():
    async with FakePV() as pv:
        pv.cam()["currentPipelineSettings"].update(cameraExposureRaw=10.0, cameraGain=32)
        st = await measure_image("127.0.0.1", pv.cam()["inputStreamPort"], count=4)
    assert st.frames == 4 and abs(st.mean - 20) < 2


async def test_gain_probe_finds_sensor_range(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    logs = []
    async with FakePV() as pv:
        rc = await run_probe("127.0.0.1", pv.port, None, ["gain"], 0.05, log=logs.append)
        final = pv.cam()["currentPipelineSettings"]
    assert rc == 0
    assert (final["cameraGain"], final["cameraAutoExposure"], final["cameraExposureRaw"]) == (75, True, 20.0)
    data = json.loads((tmp_path / "results" / "127_0_0_1_front_probe.json").read_text())
    g = data["results"]["cameraGain"]
    assert g["responds"] and (g["effective_min"], g["effective_max"]) == (16, 80), g
    assert pv.rejected == []
