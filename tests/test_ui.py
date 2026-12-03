import asyncio
import json
import urllib.request

from websockets.asyncio.client import connect

from calibrator.ui.server import UIServer

from .fake_pv import FakePV

FAST = {"seconds": 0.4, "settle": 0.05}


async def _ui():
    srv = UIServer("127.0.0.1", 0, console=lambda *_: None)
    ready = asyncio.Event()
    task = asyncio.create_task(srv.serve(ready))
    await asyncio.wait_for(ready.wait(), 5)
    return srv, task


async def _wait_for(ws, pred, timeout=60.0):
    async with asyncio.timeout(timeout):
        while True:
            m = json.loads(await ws.recv())
            if pred(m):
                return m


async def test_serves_page():
    srv, task = await _ui()
    try:
        html = await asyncio.to_thread(
            lambda: urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/").read().decode())
        assert "<title>PV Auto-Calibrator</title>" in html and "ws://" in html
    finally:
        task.cancel()


async def test_connect_calibrate_and_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    srv, task = await _ui()
    try:
        async with FakePV(result_hz=50) as pv, connect(f"ws://127.0.0.1:{srv.port}/ws") as ws:
            await _wait_for(ws, lambda m: m["type"] == "hello")
            await ws.send(json.dumps({"cmd": "connect", "host": "127.0.0.1", "port": pv.port}))
            st = await _wait_for(ws, lambda m: m["type"] == "status" and m.get("connected"))
            cam = st["report"]["cameras"][0]
            assert cam["nickname"] == "front" and cam["outputStreamPort"] is not None

            await ws.send(json.dumps({"cmd": "calibrate", "camera": "front",
                                      "options": {**FAST, "tags": "3, 7"}}))
            await _wait_for(ws, lambda m: m["type"] == "job" and m["state"] == "running")
            plan = await _wait_for(ws, lambda m: m["type"] == "plan")
            assert plan["planned"] > 30
            trial = await _wait_for(ws, lambda m: m["type"] == "trial")
            assert trial["label"] == "baseline"
            res = await _wait_for(ws, lambda m: m["type"] == "result", timeout=120)
            assert res["recommended"]["decimate"] == 2 and res["after"]["feasible"] and not res["applied"]
            done = await _wait_for(ws, lambda m: m["type"] == "job" and m["state"] != "running")
            assert done["state"] == "done"
            assert pv.cam()["currentPipelineSettings"]["cameraGain"] == 75  # restored (suggest-only)

            # apply the result from the UI
            await ws.send(json.dumps({"cmd": "apply", "result": res}))
            done = await _wait_for(ws, lambda m: m["type"] == "job" and m["state"] != "running")
            assert done["state"] == "done", done
            for k, v in res["recommended"].items():
                assert pv.cam()["currentPipelineSettings"][k] == v, k
            await ws.send(json.dumps({"cmd": "list_files"}))
            files = await _wait_for(ws, lambda m: m["type"] == "files")
            assert files["results"] and files["backups"]
    finally:
        task.cancel()


async def test_stop_restores_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    srv, task = await _ui()
    try:
        async with FakePV(result_hz=50) as pv, connect(f"ws://127.0.0.1:{srv.port}/ws") as ws:
            await ws.send(json.dumps({"cmd": "connect", "host": "127.0.0.1", "port": pv.port}))
            await _wait_for(ws, lambda m: m["type"] == "status" and m.get("connected"))
            await ws.send(json.dumps({"cmd": "calibrate", "camera": "front", "options": FAST}))
            await _wait_for(ws, lambda m: m["type"] == "trial" and m["n"] >= 4)
            assert pv.cam()["currentPipelineSettings"]["cameraAutoExposure"] is False  # mid-run
            await ws.send(json.dumps({"cmd": "stop"}))
            done = await _wait_for(ws, lambda m: m["type"] == "job" and m["state"] != "running")
            assert done["state"] == "stopped"
            ps = pv.cam()["currentPipelineSettings"]
            assert ps["cameraAutoExposure"] is True and ps["cameraExposureRaw"] == 20.0
    finally:
        task.cancel()


async def test_friendly_errors():
    srv, task = await _ui()
    try:
        async with connect(f"ws://127.0.0.1:{srv.port}/ws") as ws:
            await ws.send(json.dumps({"cmd": "calibrate", "camera": "x", "options": {}}))
            err = await _wait_for(ws, lambda m: m["type"] == "error")
            assert "Connect to PhotonVision first" in err["message"]
            await ws.send(json.dumps({"cmd": "connect", "host": "127.0.0.1", "port": 1}))
            err = await _wait_for(ws, lambda m: m["type"] == "error")
            assert "Could not reach PhotonVision" in err["message"]
    finally:
        task.cancel()
