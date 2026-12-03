import asyncio

from calibrator.inspect_cmd import build_report, render, run_inspect
from calibrator.pv_client import PhotonVisionClient
from calibrator.schema import is_apriltag_pipeline, pipeline_type_name

from .fake_pv import FakePV


async def test_client_reads_settings_and_live_stats():
    async with FakePV() as pv:
        async with PhotonVisionClient("127.0.0.1", pv.port) as c:
            await asyncio.sleep(1.0)
            assert "Arducam_OV9281_USB_Camera" in c.cameras
            assert c.metrics["cpuTemp"] == 55.0
            s = c.live_stats("Arducam_OV9281_USB_Camera")
            assert s and s.samples >= 5
            assert 98 <= s.fps_mean <= 100
            assert s.tag_ids == [3, 7]
            assert s.target_frames_pct == 100


async def test_report_uses_camera_ranges_not_0_100():
    async with FakePV() as pv:
        async with PhotonVisionClient("127.0.0.1", pv.port) as c:
            await asyncio.sleep(0.5)
            rep = build_report(c, 5)
    cam = rep["cameras"][0]
    exp = next(r for r in cam["cameraSettings"] if r["key"] == "cameraExposureRaw")
    assert (exp["min"], exp["max"], exp["scale"]) == (1.0, 5000.0, "log")
    gain = next(r for r in cam["cameraSettings"] if r["key"] == "cameraGain")
    assert gain["supported"] and not gain["range_known"]  # USB gain must be probed
    red = next(r for r in cam["cameraSettings"] if r["key"] == "cameraRedGain")
    assert not red["supported"]
    assert {r["key"] for r in cam["aprilTagSettings"]} >= {"decimate", "threads", "decisionMargin"}
    text = render(rep)
    assert "1 .. 5000  log" in text and "(probe)" in text


async def test_set_pipeline_settings_message_format():
    async with FakePV() as pv:
        async with PhotonVisionClient("127.0.0.1", pv.port) as c:
            await c.set_pipeline_settings("cam", cameraExposureRaw=12)
            await asyncio.sleep(0.2)
    assert pv.received == [{"changePipelineSetting": {"cameraUniqueName": "cam", "cameraExposureRaw": 12}}]


async def test_inspect_unreachable_host_returns_error(capsys):
    rc = await run_inspect(["127.0.0.1"], 1, 0.1, False)
    assert rc == 1
    assert "could not connect" in capsys.readouterr().out


async def test_inspect_is_read_only(capsys):
    async with FakePV() as pv:
        rc = await run_inspect(["127.0.0.1"], pv.port, 0.5, False)
    assert rc == 0 and pv.received == []
    assert "Camera 'front'" in capsys.readouterr().out


def test_pipeline_type_ordinals_match_photonvision():
    assert pipeline_type_name({"pipelineType": 5}) == "AprilTag"
    assert is_apriltag_pipeline({"pipelineType": 5})
    assert pipeline_type_name({"pipelineType": 2}) == "Driver mode"
    assert not is_apriltag_pipeline({"pipelineType": 2})
    assert pipeline_type_name({"pipelineType": 3}) == "Reflective"
    assert pipeline_type_name({"pipelineType": 4}) == "Colored shape"
    # Older PhotonVision where AprilTag was ordinal 4 (pre-FocusCamera)
    assert is_apriltag_pipeline({"pipelineType": 4, "decimate": 2, "tagFamily": 0})
    # Aruco has tagFamily but not decimate
    assert pipeline_type_name({"pipelineType": 6, "tagFamily": 0}) == "Aruco"
    assert not is_apriltag_pipeline({"pipelineType": 6, "tagFamily": 0})


def test_render_ram_percent_from_mb():
    text = render({"host": "10.15.77.135", "metrics": {"cpuUtil": 45, "cpuTemp": 55, "ramMem": 2000, "ramUtil": 600},
                   "cameras": []})
    assert "RAM 30%" in text
