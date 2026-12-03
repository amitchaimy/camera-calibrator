import json

from websockets.asyncio.client import connect

from calibrator.search import SearchConfig, run_calibrate

from .fake_pv import FakePV
from .test_ui import FAST as UI_FAST, _ui, _wait_for

FAST = dict(settle_s=0.05, duration_s=0.4)


def _dim_scene(monkeypatch):
    """Patch the fake camera so the scene light can be changed between positions."""
    import tests.fake_pv as fp
    light = [1.0]
    orig = fp.simulated_mean
    monkeypatch.setattr(fp, "simulated_mean", lambda ps: orig(ps) * light[0])
    return light


async def test_wizard_picks_settings_that_work_in_the_worst_position(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    light = _dim_scene(monkeypatch)
    steps = []

    async def user(step):
        steps.append(step)
        light[0] = 0.55  # position 2 is much darker: the 1-scene winner gets too dark for the far tag
        return {"action": "continue", "tags": [3, 7]}

    logs = []
    async with FakePV(result_hz=50) as pv:
        cfg = SearchConfig(**FAST, expected_tags={3, 7}, positions=2)
        rc = await run_calibrate("127.0.0.1", pv.port, None, cfg, apply=False, log=logs.append,
                                 wait_for_user=user)
        assert pv.cam()["currentPipelineSettings"]["cameraAutoExposure"] is True  # restored
    text = "\n".join(logs)
    assert rc == 0, text
    assert len(steps) == 1 and steps[0]["position"] == 2 and steps[0]["tags"] == [3, 7]
    data = json.loads((tmp_path / "results" / "127_0_0_1_front_calibration.json").read_text())
    pos = data["positions"]
    assert [p["name"] for p in pos] == ["Position 1", "Position 2"]
    assert all(p["feasible"] for p in pos), pos
    # the single-scene winner loses the far tag in the dark; the wizard's pick doesn't
    assert pos[1]["single_winner_detect"] < 0.98 <= pos[1]["detect"]


async def test_wizard_finish_early_and_empty_position(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import tests.fake_pv as fp
    orig = fp.simulate_result
    blind = [False]
    monkeypatch.setattr(fp, "simulate_result",
                        lambda cam, rng: {"fps": 100.0, "latency": 10.0, "targets": []} if blind[0] else orig(cam, rng))
    answers = iter([{"action": "continue", "tags": []}, {"action": "finish"}])

    async def user(step):
        blind[0] = True  # the user forgot to put a tag in view at position 2
        return next(answers)

    logs = []
    async with FakePV(result_hz=50) as pv:
        cfg = SearchConfig(**FAST, positions=4)
        rc = await run_calibrate("127.0.0.1", pv.port, None, cfg, apply=False, log=logs.append,
                                 wait_for_user=user)
    text = "\n".join(logs)
    assert rc == 0, text
    data = json.loads((tmp_path / "results" / "127_0_0_1_front_calibration.json").read_text())
    assert [p["name"] for p in data["positions"]] == ["Position 1"]
    assert any("Position 2 no tag was seen" in a for a in data["advice"])
    assert data["recommended"]["decimate"] == 2


async def test_wizard_through_the_ui(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    srv, task = await _ui()
    try:
        async with FakePV(result_hz=50) as pv, connect(f"ws://127.0.0.1:{srv.port}/ws") as ws:
            await ws.send(json.dumps({"cmd": "connect", "host": "127.0.0.1", "port": pv.port}))
            await _wait_for(ws, lambda m: m["type"] == "status" and m.get("connected"))
            await ws.send(json.dumps({"cmd": "calibrate", "camera": "front",
                                      "options": {**UI_FAST, "tags": "3,7", "positions": 2}}))
            step = await _wait_for(ws, lambda m: m["type"] == "wizard_step", timeout=120)
            assert step["position"] == 2 and step["of"] == 2 and step["suggestion"].startswith("Far")
            await ws.send(json.dumps({"cmd": "wizard", "action": "continue", "tags": "3, 7"}))
            await _wait_for(ws, lambda m: m["type"] == "wizard_done")
            res = await _wait_for(ws, lambda m: m["type"] == "result", timeout=120)
            assert [p["name"] for p in res["positions"]] == ["Position 1", "Position 2"]
            await ws.send(json.dumps({"cmd": "wizard", "action": "continue"}))  # not waiting any more
            err = await _wait_for(ws, lambda m: m["type"] == "error")
            assert "isn't waiting" in err["message"]
    finally:
        task.cancel()
