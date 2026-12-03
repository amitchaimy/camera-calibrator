"""Client for a PhotonVision instance, using the same websocket the web UI uses.

Protocol (checked against PhotonVision v2026.3.4 source):
  * Endpoint: ws://<host>:5800/websocket_data, binary msgpack frames both ways.
  * On connect the server sends the full config:
        {"cameraSettings": [UICameraConfiguration...], "settings": {...}}
  * Then it streams small single-key messages, e.g.
        {"metrics": {...cpuTemp, cpuUtil...}}
        {"updatePipelineResult": {<uniqueName>: {"fps", "latency", "targets", "sequenceID"}}}  (10 Hz)
        {"mutatePipelineSettings": {...}}   (only to OTHER clients, no camera name)
  * To change a setting on the camera's ACTIVE pipeline, send:
        {"changePipelineSetting": {"cameraUniqueName": <uniqueName>, <key>: <value>, ...}}
"""

from __future__ import annotations

import asyncio
import statistics
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import msgpack
import websockets

from .schema import ordered_batches

DEFAULT_PORT = 5800
WS_PATH = "/websocket_data"


@dataclass
class LiveSample:
    t: float  # local monotonic receive time
    fps: float
    latency_ms: float
    targets: list[dict[str, Any]]
    sequence_id: int | None


@dataclass
class LiveStats:
    samples: int
    fps_mean: float
    fps_min: float
    latency_mean_ms: float
    latency_p95_ms: float
    target_frames_pct: float  # % of samples that saw at least one target
    tag_ids: list[int] = field(default_factory=list)
    ambiguity_mean: float | None = None


class PhotonVisionClient:
    def __init__(self, host: str, port: int = DEFAULT_PORT, *, history: int = 600):
        self.host = host
        self.port = port
        self.url = f"ws://{host}:{port}{WS_PATH}"
        self.cameras: dict[str, dict[str, Any]] = {}
        self.general: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self._samples: dict[str, deque[LiveSample]] = defaultdict(lambda: deque(maxlen=history))
        self._ws: websockets.ClientConnection | None = None
        self._reader_task: asyncio.Task | None = None
        self._settings_event = asyncio.Event()

    # ---------- connection ----------
    async def connect(self, timeout: float = 5.0) -> None:
        self._ws = await asyncio.wait_for(
            websockets.connect(self.url, max_size=None, ping_interval=2, ping_timeout=10),
            timeout,
        )
        self._reader_task = asyncio.create_task(self._reader())
        await asyncio.wait_for(self._settings_event.wait(), timeout)

    async def close(self) -> None:
        if self._reader_task:
            self._reader_task.cancel()
        if self._ws:
            await self._ws.close()

    async def __aenter__(self) -> "PhotonVisionClient":
        await self.connect()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    async def _reader(self) -> None:
        assert self._ws is not None
        async for raw in self._ws:
            if isinstance(raw, str):  # server only sends binary today; ignore anything else
                continue
            try:
                msg = msgpack.unpackb(raw, raw=False, strict_map_key=False)
            except Exception:
                continue
            if isinstance(msg, dict):
                self._handle(msg)

    def _handle(self, msg: dict[str, Any]) -> None:
        now = time.monotonic()
        if "cameraSettings" in msg:
            self.cameras = {c["uniqueName"]: c for c in msg["cameraSettings"] or []}
            self._settings_event.set()
        if "settings" in msg and isinstance(msg["settings"], dict):
            self.general = msg["settings"]
        if "metrics" in msg and isinstance(msg["metrics"], dict):
            self.metrics.update(msg["metrics"])
        # NOTE: "mutatePipelineSettings" is broadcast to OTHER clients only, and (in v2026.3.4)
        # without the camera name, so we can't attribute it. We track our own writes instead
        # and use fetch_cameras() for authoritative read-back.
        if "updatePipelineResult" in msg:
            for name, res in (msg["updatePipelineResult"] or {}).items():
                self._samples[name].append(
                    LiveSample(
                        t=now,
                        fps=float(res.get("fps", 0.0)),
                        latency_ms=float(res.get("latency", 0.0)),
                        targets=res.get("targets") or [],
                        sequence_id=res.get("sequenceID"),
                    )
                )

    # ---------- writes (`inspect` never calls these) ----------
    async def set_pipeline_settings(self, unique_name: str, **settings: Any) -> dict[str, Any]:
        """Change settings on the camera's ACTIVE pipeline (same message the web UI sends).

        Values are coerced to PhotonVision's Java types; auto-mode switches are sent last.
        NOTE: PhotonVision saves every change to its config on disk immediately.
        Returns the coerced values that were sent.
        """
        assert self._ws is not None
        sent: dict[str, Any] = {}
        for batch in ordered_batches(settings):
            payload = {"changePipelineSetting": {"cameraUniqueName": unique_name, **batch}}
            await self._ws.send(msgpack.packb(payload, use_bin_type=True))
            sent.update(batch)
        cam = self.cameras.get(unique_name)
        if cam is not None:  # server doesn't echo to us; keep our cache in sync
            cam.setdefault("currentPipelineSettings", {}).update(sent)
        return sent

    async def fetch_cameras(self, timeout: float = 5.0) -> dict[str, dict[str, Any]]:
        """Authoritative read-back: open a fresh connection and return its full camera config."""
        fresh = PhotonVisionClient(self.host, self.port)
        try:
            await fresh.connect(timeout)
            return fresh.cameras
        finally:
            await fresh.close()

    # ---------- reads ----------
    def clear_samples(self, unique_name: str) -> None:
        self._samples[unique_name].clear()

    def live_stats(self, unique_name: str, window_s: float | None = None) -> LiveStats | None:
        samples = list(self._samples.get(unique_name, ()))
        if window_s is not None:
            cutoff = time.monotonic() - window_s
            samples = [s for s in samples if s.t >= cutoff]
        if not samples:
            return None
        fps = [s.fps for s in samples]
        lat = sorted(s.latency_ms for s in samples)
        p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]
        with_t = [s for s in samples if s.targets]
        ids = sorted({t.get("fiducialId") for s in samples for t in s.targets if t.get("fiducialId", -1) >= 0})
        amb = [t["ambiguity"] for s in samples for t in s.targets if t.get("ambiguity", -1) >= 0]
        return LiveStats(
            samples=len(samples),
            fps_mean=statistics.fmean(fps),
            fps_min=min(fps),
            latency_mean_ms=statistics.fmean(lat),
            latency_p95_ms=p95,
            target_frames_pct=100.0 * len(with_t) / len(samples),
            tag_ids=ids,
            ambiguity_mean=statistics.fmean(amb) if amb else None,
        )
