"""A local stand-in for PhotonVision that speaks the same protocol (v2026.3.4) as the real one:
  * ws://localhost:5800/websocket_data  (msgpack: cameraSettings, metrics, updatePipelineResult,
    changePipelineSetting with Java-type checks, mutatePipelineSettings to other clients)
  * http://localhost:1181/stream.mjpg   raw camera
  * http://localhost:1182/stream.mjpg   annotated (open it in a browser to watch detections)
So every pv-autocal command works against it unchanged:  pv-autocal calibrate localhost
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import cv2
import msgpack
from websockets.asyncio.server import serve

from ..schema import APRILTAG_PIPELINE_TYPE
from .pipeline import VisionLoop

INT_FIELDS = {"cameraGain", "cameraBrightness", "cameraRedGain", "cameraBlueGain", "decimate",
              "threads", "decisionMargin", "numIterations", "hammingDist", "cameraVideoModeIndex"}
BOOL_FIELDS = {"cameraAutoExposure", "cameraAutoWhiteBalance", "refineEdges"}
DOUBLE_FIELDS = {"cameraExposureRaw", "cameraWhiteBalanceTemp", "blur"}


class TestModeServer:
    __test__ = False  # not a pytest test class

    def __init__(self, source, *, nickname: str = "webcam", unique_name: str = "TestMode_USB_Camera",
                 ws_port: int = 5800, raw_port: int = 1181, out_port: int = 1182, host: str = "0.0.0.0",
                 log=print):
        self.source, self.log = source, log
        self.host, self.ws_port, self.raw_port, self.out_port = host, ws_port, raw_port, out_port
        self.nickname, self.unique_name = nickname, unique_name
        self.lock = threading.Lock()
        self.settings: dict[str, Any] = {}
        self.loop: VisionLoop | None = None
        self._clients: set = set()

    # ---------- PhotonVision-shaped config ----------
    def _init_settings(self) -> None:
        i = self.source.info
        self.settings.update({
            "pipelineType": APRILTAG_PIPELINE_TYPE, "pipelineNickname": "AprilTag", "tagFamily": 0,
            "cameraAutoExposure": True, "cameraExposureRaw": 20.0,
            "cameraMinExposureRaw": i["exposure_min"], "cameraMaxExposureRaw": i["exposure_max"],
            "cameraGain": i["gain_now"] if i["gain_supported"] else -1, "cameraBrightness": 50,
            "cameraRedGain": -1, "cameraBlueGain": -1,
            "cameraAutoWhiteBalance": True, "cameraWhiteBalanceTemp": 4000.0, "cameraVideoModeIndex": 0,
            # PhotonVision AprilTag defaults
            "decimate": 1, "blur": 0.0, "threads": 4, "decisionMargin": 35, "numIterations": 40,
            "refineEdges": True, "hammingDist": 0,
        })

    def camera_config(self) -> dict[str, Any]:
        i = self.source.info
        with self.lock:
            ps = dict(self.settings)
        return {
            "uniqueName": self.unique_name, "nickname": self.nickname, "cameraPath": f"testmode:{i['backend']}",
            "isConnected": True, "hasConnected": True, "isCSICamera": False, "deactivated": False,
            "currentPipelineIndex": 0, "pipelineNicknames": ["AprilTag"], "fpsLimit": -1,
            "minExposureRaw": i["exposure_min"], "maxExposureRaw": i["exposure_max"],
            "minWhiteBalanceTemp": 2800.0, "maxWhiteBalanceTemp": 6500.0,
            "inputStreamPort": self.raw_port, "outputStreamPort": self.out_port,
            "videoFormatList": {0: {"fps": i["fps"], "width": i["width"], "height": i["height"],
                                    "pixelFormat": "kMJPEG"}},
            "currentPipelineSettings": ps, "calibrations": [], "fov": 70.0,
        }

    def _apply(self, data: dict[str, Any]) -> list[tuple[str, Any]]:
        if data.get("cameraUniqueName") != self.unique_name:
            self.log(f"[testmode] ignoring change for unknown camera {data.get('cameraUniqueName')!r}")
            return []
        changed = []
        with self.lock:
            for k, v in data.items():
                if k == "cameraUniqueName":
                    continue
                # Same strictness as PhotonVision's reflection setter, so type bugs show up here
                if (k in INT_FIELDS and (not isinstance(v, int) or isinstance(v, bool))) or \
                        (k in BOOL_FIELDS and not isinstance(v, (bool, int))) or \
                        (k in DOUBLE_FIELDS and not isinstance(v, (int, float))):
                    self.log(f"[testmode] REJECTED {k}={v!r} ({type(v).__name__}) - PhotonVision would too")
                    continue
                if k not in self.settings:
                    self.log(f"[testmode] unknown setting {k}={v!r} (PhotonVision would log an error)")
                    continue
                self.settings[k] = v
                changed.append((k, v))
        if changed:
            self.log("[testmode] set " + ", ".join(f"{k}={v}" for k, v in changed))
        return changed

    # ---------- websocket ----------
    async def _ws_handler(self, ws):
        self._clients.add(ws)
        try:
            await ws.send(msgpack.packb({"cameraSettings": [self.camera_config()],
                                         "settings": {"general": {"version": "testmode"}}}))

            async def recv():
                async for raw in ws:
                    try:
                        msg = msgpack.unpackb(raw, raw=False, strict_map_key=False)
                    except Exception:
                        continue
                    if isinstance(msg, dict) and "changePipelineSetting" in msg:
                        for k, v in self._apply(msg["changePipelineSetting"]):
                            for other in list(self._clients - {ws}):
                                try:
                                    await other.send(msgpack.packb({"mutatePipelineSettings": {k: v}}))
                                except Exception:
                                    pass

            await recv()
        finally:
            self._clients.discard(ws)

    async def _publish(self) -> None:
        import psutil
        last_seq, tick = -1, 0
        while True:
            await asyncio.sleep(0.1)  # PhotonVision sends UI results at 10 Hz
            tick += 1
            r = self.loop.result
            msgs = []
            if r.sequence_id != last_seq:
                last_seq = r.sequence_id
                msgs.append({"updatePipelineResult": {self.unique_name: {
                    "sequenceID": r.sequence_id, "fps": r.fps, "latency": r.latency_ms, "targets": r.targets}}})
            if tick % 10 == 0:
                msgs.append({"metrics": {"cpuUtil": psutil.cpu_percent(), "ramUtil": psutil.virtual_memory().percent}})
            for m in msgs:
                data = msgpack.packb(m)
                for c in list(self._clients):
                    try:
                        await c.send(data)
                    except Exception:
                        pass

    # ---------- MJPEG ----------
    async def _mjpeg(self, reader, writer, annotated: bool):
        try:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace;boundary=frame\r\n"
                         b"Cache-Control: no-cache\r\n\r\n")
            last = None
            while True:
                frame = self.loop.annotated if annotated else self.loop.raw_frame
                if frame is None or frame is last:
                    await asyncio.sleep(0.005)
                    continue
                last = frame
                ok, jpg = await asyncio.to_thread(cv2.imencode, ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    continue
                b = jpg.tobytes()
                writer.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                             + str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n")
                await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()

    # ---------- lifecycle ----------
    async def serve(self, ready: asyncio.Event | None = None) -> None:
        await asyncio.to_thread(self.source.open)
        self._init_settings()
        self.loop = VisionLoop(self.source, self.settings, self.lock)
        self.loop.start()
        try:
            async with serve(self._ws_handler, self.host, self.ws_port, max_size=None) as ws_srv:
                raw = await asyncio.start_server(lambda r, w: self._mjpeg(r, w, False), self.host, self.raw_port)
                out = await asyncio.start_server(lambda r, w: self._mjpeg(r, w, True), self.host, self.out_port)
                self.ws_port = ws_srv.sockets[0].getsockname()[1] if self.ws_port == 0 else self.ws_port
                self.raw_port = raw.sockets[0].getsockname()[1]
                self.out_port = out.sockets[0].getsockname()[1]
                i = self.source.info
                self.log(f"Test mode running: {i['backend']} camera {i['width']}x{i['height']} @ {i['fps']} fps")
                self.log(f"  websocket : ws://localhost:{self.ws_port}/websocket_data")
                self.log(f"  watch     : http://localhost:{self.out_port}/stream.mjpg  (annotated)")
                self.log(f"  try       : pv-autocal inspect localhost   |   pv-autocal calibrate localhost")
                self.log("  Ctrl+C to stop")
                pub = asyncio.create_task(self._publish())
                if ready:
                    ready.set()
                try:
                    await asyncio.Future()  # run forever
                finally:
                    pub.cancel()
                    raw.close()
                    out.close()
        finally:
            self.loop.stop()
            self.source.close()
