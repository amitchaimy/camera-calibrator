"""Safe changes: back up a camera's settings before touching them, restore them afterwards.

PhotonVision writes every setting change to its config on disk, so if this program died
mid-run the test values would stick. Therefore:
  1. Before the first change, the original settings are saved to backups/<...>.json.
  2. On normal exit, an exception or Ctrl+C, the original values are written back and
     verified with a fresh read.
  3. If the laptop itself dies, run:  pv-autocal restore backups/<file>.json
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from .errors import CalibrationError
from .pv_client import PhotonVisionClient
from .schema import coerce, snapshot

BACKUP_DIR = Path("backups")


class RestoreError(RuntimeError):
    pass


def _same(key: str, a: Any, b: Any) -> bool:
    try:
        return coerce(key, a) == coerce(key, b) or abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return a == b


def find_camera(client: PhotonVisionClient, selector: str | None) -> dict[str, Any]:
    cams = list(client.cameras.values())
    if selector is None:
        if len(cams) == 1:
            return cams[0]
        names = ", ".join(f"'{c.get('nickname')}'" for c in cams) or "none"
        raise CalibrationError(f"Several cameras on {client.host} ({names}); pick one with --camera")
    for c in cams:
        if selector in (c.get("uniqueName"), c.get("nickname")):
            return c
    raise CalibrationError(f"No camera '{selector}' on {client.host}")


class SettingsGuard:
    """async with SettingsGuard(client, cam) as g: await g.apply(cameraGain=40) ..."""

    def __init__(self, client: PhotonVisionClient, camera: dict[str, Any], *,
                 keep: bool = False, backup_dir: Path = BACKUP_DIR, log=print):
        self.client = client
        self.name: str = camera["uniqueName"]
        self.nickname = camera.get("nickname")
        self.pipeline_index = camera.get("currentPipelineIndex")
        self.original = snapshot(camera.get("currentPipelineSettings") or {})
        self.keep = keep
        self.backup_dir = backup_dir
        self.backup_path: Path | None = None
        self.touched: set[str] = set()
        self.log = log

    async def __aenter__(self) -> "SettingsGuard":
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        safe = "".join(ch if ch.isalnum() else "_" for ch in f"{self.client.host}_{self.nickname or self.name}")
        self.backup_path = self.backup_dir / f"{safe}_{stamp}.json"
        self.backup_path.write_text(json.dumps({
            "host": self.client.host, "port": self.client.port,
            "uniqueName": self.name, "nickname": self.nickname,
            "pipelineIndex": self.pipeline_index, "settings": self.original,
            "savedAt": stamp,
        }, indent=2))
        self.log(f"Backed up '{self.nickname}' settings to {self.backup_path}")
        return self

    async def apply(self, **settings: Any) -> dict[str, Any]:
        sent = await self.client.set_pipeline_settings(self.name, **settings)
        self.touched.update(sent)
        return sent

    async def verify(self, expected: dict[str, Any], timeout: float = 3.0) -> dict[str, tuple[Any, Any]]:
        """Read back from PhotonVision until it matches or `timeout` passes (PhotonVision applies
        messages asynchronously). Returns {key: (expected, actual)} for remaining mismatches."""
        deadline = time.monotonic() + timeout
        while True:
            bad = await self._verify_once(expected)
            if not bad or time.monotonic() > deadline:
                return bad
            await asyncio.sleep(0.25)

    async def _verify_once(self, expected: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
        cams = await self.client.fetch_cameras()
        cam = cams.get(self.name)
        if cam is None:
            raise RestoreError(f"camera {self.name} disappeared from PhotonVision")
        if cam.get("currentPipelineIndex") != self.pipeline_index:
            raise RestoreError(
                f"active pipeline changed ({self.pipeline_index} -> {cam.get('currentPipelineIndex')}); "
                "someone switched pipelines during calibration"
            )
        actual = cam.get("currentPipelineSettings") or {}
        return {k: (v, actual.get(k)) for k, v in expected.items() if not _same(k, v, actual.get(k))}

    async def restore(self) -> None:
        if not self.touched:
            return
        original = {k: self.original[k] for k in self.touched if k in self.original}
        await self.client.set_pipeline_settings(self.name, **original)
        bad = await self.verify(original)
        if bad:
            raise RestoreError(f"restore did not stick: {bad}; use pv-autocal restore {self.backup_path}")
        self.log(f"Restored original settings of '{self.nickname}' ({len(original)} values, verified)")
        self.touched.clear()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self.keep and exc_type is None:
            self.log(f"Keeping new settings. Original values are in {self.backup_path}")
            return
        await self.restore()


async def restore_from_backup(path: Path, host: str | None = None, port: int | None = None, log=print) -> int:
    data = json.loads(Path(path).read_text())
    client = PhotonVisionClient(host or data["host"], port or data["port"])
    await client.connect()
    try:
        cam = client.cameras.get(data["uniqueName"])
        if cam is None:
            log(f"Camera {data['uniqueName']} not found on {client.host}")
            return 1
        if cam.get("currentPipelineIndex") != data["pipelineIndex"]:
            log(f"Warning: active pipeline is {cam.get('currentPipelineIndex')}, backup was taken on "
                f"pipeline {data['pipelineIndex']}. Switch pipelines in the UI first, then rerun.")
            return 1
        guard = SettingsGuard(client, cam, log=log)
        await client.set_pipeline_settings(data["uniqueName"], **data["settings"])
        bad = await guard.verify(data["settings"])
        if bad:
            log(f"Some values did not stick: {bad}")
            return 1
        log(f"Restored {len(data['settings'])} settings on '{data.get('nickname')}' from {path}")
        return 0
    finally:
        await client.close()


async def apply_settings(host: str, port: int, unique_name: str, settings: dict[str, Any],
                         pipeline_index: int | None = None, log=print) -> int:
    """Write settings (e.g. a calibration's recommendation) and keep them. A backup of what was
    there is saved first; if the values don't stick, the originals are restored."""
    client = PhotonVisionClient(host, port)
    await client.connect()
    try:
        cam = client.cameras.get(unique_name)
        if cam is None:
            raise CalibrationError(f"Camera {unique_name} not found on {host}")
        if pipeline_index is not None and cam.get("currentPipelineIndex") != pipeline_index:
            raise CalibrationError(
                f"Active pipeline is {cam.get('currentPipelineIndex')}, but these settings were found "
                f"on pipeline {pipeline_index}. Switch pipelines in PhotonVision first.")
        async with SettingsGuard(client, cam, keep=True, log=log) as guard:
            await guard.apply(**settings)
            bad = await guard.verify(settings)
            if bad:
                guard.keep = False  # __aexit__ restores the originals
                log(f"Some values did not stick: {bad}; restoring the previous values")
                return 1
        log(f"Applied {len(settings)} settings to '{cam.get('nickname')}' (verified). "
            f"Previous values saved in {guard.backup_path}")
        return 0
    finally:
        await client.close()


async def apply_results_file(path: Path, log=print) -> int:
    data = json.loads(Path(path).read_text())
    return await apply_settings(data["host"], data.get("port", 5800), data["uniqueName"],
                                data["recommended"], data.get("pipelineIndex"), log)
