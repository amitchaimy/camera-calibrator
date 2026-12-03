"""Fake PhotonVision for tests: websocket (msgpack, v2026.3.4 messages) + MJPEG camera stream.

The simulated camera image brightness depends on the settings, with a USB-style sensor whose
real gain range is 16..80 of the 0-100 UI value (below 16 and above 80 do nothing).
"""

from __future__ import annotations

import asyncio
import copy
import io
import random
from typing import Any

import msgpack
from PIL import Image
from websockets.asyncio.server import serve

# Java field types in PhotonVision -> what the reflection setter accepts
INT_FIELDS = {"cameraGain", "cameraBrightness", "cameraRedGain", "cameraBlueGain", "decimate",
              "threads", "decisionMargin", "numIterations", "hammingDist", "cameraVideoModeIndex"}
BOOL_FIELDS = {"cameraAutoExposure", "cameraAutoWhiteBalance", "refineEdges"}

SENSOR_GAIN_MIN, SENSOR_GAIN_MAX = 16, 80

USB_CAM = {
    "uniqueName": "Arducam_OV9281_USB_Camera",
    "nickname": "front",
    "isConnected": True,
    "isCSICamera": False,
    "currentPipelineIndex": 0,
    "minExposureRaw": 1.0,
    "maxExposureRaw": 5000.0,
    "minWhiteBalanceTemp": 2800.0,
    "maxWhiteBalanceTemp": 6500.0,
    "fpsLimit": -1,
    "inputStreamPort": 0,  # filled in when the fake starts
    "outputStreamPort": 0,
    "videoFormatList": {0: {"fps": 100, "width": 1280, "height": 800, "pixelFormat": "kMJPEG"}},
    "currentPipelineSettings": {
        "pipelineType": 5, "cameraExposureRaw": 20.0, "cameraGain": 75, "cameraBrightness": 50,
        "cameraRedGain": -1, "cameraBlueGain": -1, "cameraAutoExposure": True,
        "cameraAutoWhiteBalance": False, "cameraWhiteBalanceTemp": 4000.0, "cameraVideoModeIndex": 0,
        "decimate": 2, "blur": 0.0, "threads": 4, "decisionMargin": 35, "numIterations": 40,
        "refineEdges": True,
    },
}


def simulated_mean(ps: dict[str, Any]) -> float:
    gain = min(max(ps["cameraGain"], SENSOR_GAIN_MIN), SENSOR_GAIN_MAX) / SENSOR_GAIN_MIN
    v = ps["cameraExposureRaw"] * gain + (ps["cameraBrightness"] - 50) * 0.8
    return max(0.0, min(255.0, v))


def simulate_result(cam: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Pipeline result that depends on the settings, roughly like a real Pi + OV9281:
    - decimate 1 is too slow (60 fps), decimate >= 3 loses the far tag (id 3)
    - fewer than 4 threads is slower
    - exposure longer than a frame (100 units at 100 fps) caps FPS
    - image too dark/bright -> no detections; more gain -> more jitter
    - very low decision margin + high gain -> false positive tag 99
    """
    ps = cam["currentPipelineSettings"]
    mean = simulated_mean(ps)
    dec, thr = ps.get("decimate", 2), ps.get("threads", 4)
    base = {1: 60.0, 2: 108.0, 3: 125.0, 4: 135.0}.get(dec, 135.0)
    tf = 0.4 + 0.6 * min(thr, 4) / 4 - (0.05 if thr > 4 else 0.0)
    fps = min(100.0, base * tf, 10000.0 / max(ps["cameraExposureRaw"], 1e-3)) - rng.random()
    latency = 1000.0 / fps * 1.1 + (2.0 if ps.get("refineEdges") else 0.0) + 0.02 * ps.get("numIterations", 40)
    g = min(max(ps["cameraGain"], SENSOR_GAIN_MIN), SENSOR_GAIN_MAX) / SENSOR_GAIN_MIN
    jitter = 0.02 * g * (0.7 if ps.get("blur", 0) > 0 else 1.0)
    targets = []
    if 30 <= mean <= 230:
        targets.append({"fiducialId": 7, "yaw": 5 + rng.gauss(0, jitter), "pitch": 1 + rng.gauss(0, jitter),
                        "ambiguity": 0.05, "area": 2.0})
    if dec <= 2 and 60 <= mean <= 200:
        targets.append({"fiducialId": 3, "yaw": -12 + rng.gauss(0, 2 * jitter),
                        "pitch": 0.5 + rng.gauss(0, 2 * jitter), "ambiguity": 0.12, "area": 0.2})
    if ps.get("decisionMargin", 35) < 15 and g > 3 and rng.random() < 0.3:
        targets.append({"fiducialId": 99, "yaw": 0.0, "pitch": 0.0, "ambiguity": 0.5, "area": 0.05})
    return {"fps": fps, "latency": latency, "targets": targets}


class FakePV:
    def __init__(self, cameras: list[dict[str, Any]] | None = None, result_hz: float = 10.0):
        self.cameras = copy.deepcopy(cameras if cameras is not None else [USB_CAM])
        self.result_hz = result_hz
        self.rng = random.Random(0)
        self.received: list[dict[str, Any]] = []
        self.rejected: list[tuple[str, Any]] = []  # type errors PhotonVision would only log
        self.port: int | None = None
        self._clients: set = set()

    def cam(self, i: int = 0) -> dict[str, Any]:
        return self.cameras[i]

    def _apply(self, data: dict[str, Any]) -> list[tuple[str, Any]]:
        name = data.get("cameraUniqueName")
        cam = next((c for c in self.cameras if c["uniqueName"] == name), None)
        changed = []
        if cam is None:
            return changed
        for k, v in data.items():
            if k == "cameraUniqueName":
                continue
            if k in INT_FIELDS and not isinstance(v, int):  # Java: (Integer) cast fails
                self.rejected.append((k, v))
                continue
            if k in BOOL_FIELDS and not isinstance(v, (bool, int)):
                self.rejected.append((k, v))
                continue
            if k == "cameraExposureRaw":  # USB: setting exposure forces AE off
                v = float(min(max(v, cam["minExposureRaw"]), cam["maxExposureRaw"]))
                cam["currentPipelineSettings"]["cameraAutoExposure"] = False
            cam["currentPipelineSettings"][k] = v
            changed.append((k, v))
        return changed

    async def _ws_handler(self, ws):
        self._clients.add(ws)
        await ws.send(msgpack.packb({"cameraSettings": self.cameras, "settings": {"general": {}}}))
        await ws.send(msgpack.packb({"metrics": {"cpuTemp": 55.0, "cpuUtil": 40.0, "ramUtil": 30.0}}))

        async def recv():
            async for raw in ws:
                msg = msgpack.unpackb(raw, raw=False)
                self.received.append(msg)
                if "changePipelineSetting" in msg:
                    for k, v in self._apply(msg["changePipelineSetting"]):
                        for other in list(self._clients - {ws}):  # echo to OTHER clients only
                            try:
                                await other.send(msgpack.packb({"mutatePipelineSettings": {k: v}}))
                            except Exception:
                                pass  # that client already disconnected

        rt = asyncio.create_task(recv())
        try:
            seq = 0
            while True:
                seq += 1
                res = {c["uniqueName"]: {"sequenceID": seq, **simulate_result(c, self.rng)}
                       for c in self.cameras}
                await ws.send(msgpack.packb({"updatePipelineResult": res}))
                await asyncio.sleep(1.0 / self.result_hz)
        except Exception:
            pass
        finally:
            rt.cancel()
            self._clients.discard(ws)

    def _jpeg(self, cam: dict[str, Any]) -> bytes:
        img = Image.new("L", (64, 48), int(round(simulated_mean(cam["currentPipelineSettings"]))))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=95)
        return buf.getvalue()

    async def _mjpeg_handler(self, reader, writer, cam):
        try:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace;boundary=frame\r\n\r\n")
            while True:
                j = self._jpeg(cam)
                writer.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                             + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                await writer.drain()
                await asyncio.sleep(0.01)
        except Exception:
            pass
        finally:
            writer.close()

    async def __aenter__(self):
        self._server = await serve(self._ws_handler, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        self._streams = []
        for cam in self.cameras:
            srv = await asyncio.start_server(
                lambda r, w, c=cam: self._mjpeg_handler(r, w, c), "127.0.0.1", 0)
            cam["inputStreamPort"] = srv.sockets[0].getsockname()[1]
            self._streams.append(srv)
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        for s in self._streams:
            s.close()
        await self._server.wait_closed()
