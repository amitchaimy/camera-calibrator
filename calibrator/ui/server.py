"""Local web UI: `pv-autocal ui` -> http://localhost:8770

One port serves both the page (GET /) and a websocket (/ws) that carries JSON:
  browser -> server  {"cmd": "connect" | "disconnect" | "calibrate" | "probe" | "stop" | "apply"
                       | "restore" | "list_files" | "testmode_start" | "testmode_stop", ...}
  server -> browser  {"type": "hello" | "status" | "log" | "plan" | "trial" | "result"
                       | "probe_result" | "job" | "files" | "testmode" | "error", ...}
Only one job (calibrate / probe / apply / restore) runs at a time. Stopping a job cancels it;
the SettingsGuard then restores the camera's original settings, exactly like Ctrl+C in the CLI.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import traceback
from http import HTTPStatus
from pathlib import Path
from typing import Any

from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from .. import __version__
from ..errors import CalibrationError
from ..inspect_cmd import build_report
from ..probe import RESULTS_DIR, run_probe
from ..pv_client import DEFAULT_PORT, PhotonVisionClient
from ..safety import BACKUP_DIR, apply_results_file, apply_settings, restore_from_backup
from ..search import SearchConfig, run_calibrate

INDEX = Path(__file__).with_name("index.html")


class UIServer:
    def __init__(self, listen: str = "127.0.0.1", port: int = 8770, console=print):
        self.listen, self.port, self.console = listen, port, console
        self.browsers: set = set()
        self.client: PhotonVisionClient | None = None
        self.target: tuple[str, int] | None = None
        self.job: asyncio.Task | None = None
        self.job_kind: str | None = None
        self.testmode_task: asyncio.Task | None = None
        self.testmode_info: dict[str, Any] | None = None
        self._status_task: asyncio.Task | None = None
        self.wizard_wait: asyncio.Future | None = None
        self.wizard_step: dict[str, Any] | None = None

    # ---------- plumbing ----------
    def _http(self, connection, request):
        path = request.path.split("?")[0]
        if path == "/ws":
            return None  # websocket upgrade
        if path in ("/", "/index.html"):
            body = INDEX.read_bytes()
            return Response(HTTPStatus.OK.value, "OK", Headers([
                ("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(body))),
                ("Cache-Control", "no-store")]), body)
        return connection.respond(HTTPStatus.NOT_FOUND, "not found\n")

    async def send_all(self, msg: dict[str, Any]) -> None:
        data = json.dumps(msg, default=str)
        for b in list(self.browsers):
            try:
                await b.send(data)
            except Exception:
                self.browsers.discard(b)

    def emit(self, msg: dict[str, Any]) -> None:
        asyncio.get_running_loop().create_task(self.send_all(msg))

    def log(self, *parts: Any) -> None:
        text = " ".join(str(p) for p in parts)
        for line in text.split("\n"):
            self.emit({"type": "log", "text": line, "t": time.strftime("%H:%M:%S")})

    # ---------- connection to PhotonVision (for live status) ----------
    async def connect(self, host: str, port: int) -> None:
        await self.disconnect()
        client = PhotonVisionClient(host, port)
        try:
            await client.connect(timeout=5)
        except (OSError, asyncio.TimeoutError) as e:
            raise CalibrationError(f"Could not reach PhotonVision at {host}:{port} "
                                   f"({e or type(e).__name__}). Check the IP / team number and network.")
        self.client, self.target = client, (host, port)
        self._status_task = asyncio.create_task(self._status_loop())
        self.log(f"Connected to PhotonVision at {host}:{port} ({len(client.cameras)} camera(s))")

    async def disconnect(self) -> None:
        if self._status_task:
            self._status_task.cancel()
            self._status_task = None
        if self.client:
            await self.client.close()
            self.client = None
        await self.send_all({"type": "status", "connected": False})

    async def refresh(self) -> None:
        """Re-read camera config (after a job changed settings)."""
        if self.target:
            with contextlib.suppress(Exception):
                await self.connect(*self.target)

    async def _status_loop(self) -> None:
        while True:
            try:
                rep = build_report(self.client, 2.0)
                await self.send_all({"type": "status", "connected": True, "host": self.target[0],
                                     "port": self.target[1], "report": rep,
                                     "job": self.job_kind if self.job and not self.job.done() else None})
            except Exception as e:  # keep the loop alive
                self.console(f"status error: {e}")
            if self.client and self.client._reader_task and self.client._reader_task.done():
                await self.send_all({"type": "status", "connected": False, "lost": True})
                self.log("Lost connection to PhotonVision")
                return
            await asyncio.sleep(1.0)

    # ---------- jobs ----------
    def _start_job(self, kind: str, coro_factory) -> None:
        if self.job and not self.job.done():
            raise CalibrationError(f"A {self.job_kind} is already running. Stop it first.")

        async def runner():
            await self.send_all({"type": "job", "state": "running", "kind": kind})
            state, err = "done", None
            try:
                rc = await coro_factory()
                if rc:
                    state = "warning"
            except asyncio.CancelledError:
                state = "stopped"
                self.log("Stopped. Original settings were restored.")
            except CalibrationError as e:
                state, err = "error", str(e)
                self.log(f"Error: {e}")
            except Exception as e:
                state, err = "error", f"{type(e).__name__}: {e}"
                self.log(f"Unexpected error: {err}")
                self.console(traceback.format_exc())
            finally:
                # tidy up BEFORE announcing the end, so the next command isn't refused as "busy"
                with contextlib.suppress(Exception):
                    await self.refresh()
                    await self.send_files()
                self.job, self.job_kind = None, None
                await self.send_all({"type": "job", "state": state, "kind": kind, "error": err})

        self.job_kind = kind
        self.job = asyncio.create_task(runner())

    async def wait_for_user(self, step: dict[str, Any]) -> dict[str, Any]:
        """Multi-position wizard: ask the browser to move to the next position and wait."""
        fut = asyncio.get_running_loop().create_future()
        self.wizard_wait, self.wizard_step = fut, step
        try:
            await self.send_all(step)
            self.log(f"Waiting: move to position {step['position']} of {step['of']}, then press Continue")
            return await fut
        finally:
            self.wizard_wait, self.wizard_step = None, None
            await self.send_all({"type": "wizard_done"})

    def _need_target(self) -> tuple[str, int]:
        if not self.target:
            raise CalibrationError("Connect to PhotonVision first.")
        return self.target

    async def handle(self, msg: dict[str, Any]) -> None:
        cmd = msg.get("cmd")
        if cmd == "connect":
            host = (msg.get("host") or "").strip()
            if not host:
                raise CalibrationError("Enter a host, IP address or team number.")
            await self.connect(host, int(msg.get("port") or DEFAULT_PORT))
        elif cmd == "disconnect":
            await self.disconnect()
        elif cmd == "calibrate":
            host, port = self._need_target()
            o = msg.get("options") or {}
            tags = {int(t) for t in str(o.get("tags") or "").replace(" ", "").split(",") if t.strip().isdigit()}
            cfg = SearchConfig(settle_s=float(o.get("settle", 1.0)), duration_s=float(o.get("seconds", 3.0)),
                               expected_tags=tags or None, tune_pipeline=bool(o.get("pipeline", True)),
                               fps_ratio=float(o.get("min_fps_ratio", 0.9)),
                               max_latency_ms=float(o.get("max_latency", 30)),
                               min_detect_rate=float(o.get("min_detect", 0.98)),
                               positions=max(1, min(int(o.get("positions") or 1), 6)))
            cam = msg.get("camera")
            self._start_job("calibration", lambda: run_calibrate(
                host, port, cam, cfg, bool(o.get("apply")), log=self.log, on_event=self.emit,
                wait_for_user=self.wait_for_user))
        elif cmd == "wizard":
            fut = self.wizard_wait
            if not fut or fut.done():
                raise CalibrationError("The calibration isn't waiting for a new position.")
            tags = [int(t) for t in str(msg.get("tags") or "").replace(" ", "").split(",") if t.strip().isdigit()]
            fut.set_result({"action": msg.get("action") or "continue", "tags": tags})
        elif cmd == "probe":
            host, port = self._need_target()
            keys = msg.get("settings") or ["gain"]

            async def probe():
                rc = await run_probe(host, port, msg.get("camera"), keys, float(msg.get("settle", 0.6)), log=self.log)
                await self.send_probe_results()
                return rc
            self._start_job("probe", probe)
        elif cmd == "apply":
            r = msg.get("result") or {}
            self._start_job("apply", lambda: apply_settings(
                r["host"], int(r.get("port") or DEFAULT_PORT), r["camera"], r["recommended"],
                r.get("pipelineIndex"), log=self.log))
        elif cmd == "apply_file":
            path = self._safe_file(RESULTS_DIR, msg.get("file"))
            self._start_job("apply", lambda: apply_results_file(path, log=self.log))
        elif cmd == "restore":
            path = self._safe_file(BACKUP_DIR, msg.get("file"))
            self._start_job("restore", lambda: restore_from_backup(path, log=self.log))
        elif cmd == "stop":
            if self.job and not self.job.done():
                self.log("Stopping... restoring original settings")
                self.job.cancel()
        elif cmd == "list_files":
            await self.send_files()
        elif cmd == "testmode_start":
            await self.start_testmode(msg)
        elif cmd == "testmode_stop":
            await self.stop_testmode()
        else:
            raise CalibrationError(f"unknown command {cmd!r}")

    @staticmethod
    def _safe_file(folder: Path, name: str | None) -> Path:
        p = (folder / Path(name or "").name)
        if not p.is_file():
            raise CalibrationError(f"file not found: {name}")
        return p

    async def send_files(self) -> None:
        def listing(folder: Path, pattern: str) -> list[dict[str, Any]]:
            if not folder.is_dir():
                return []
            out = []
            for p in sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)[:30]:
                try:
                    d = json.loads(p.read_text())
                except Exception:
                    continue
                out.append({"file": p.name, "nickname": d.get("nickname"), "host": d.get("host"),
                            "when": d.get("savedAt") or d.get("at"), "mtime": p.stat().st_mtime})
            return out
        await self.send_all({"type": "files", "backups": listing(BACKUP_DIR, "*.json"),
                             "results": listing(RESULTS_DIR, "*_calibration.json")})

    async def send_probe_results(self) -> None:
        for p in sorted(RESULTS_DIR.glob("*_probe.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:1]:
            with contextlib.suppress(Exception):
                await self.send_all({"type": "probe_result", **json.loads(p.read_text())})

    # ---------- test mode ----------
    async def start_testmode(self, msg: dict[str, Any]) -> None:
        if self.testmode_task and not self.testmode_task.done():
            raise CalibrationError("Test mode is already running.")
        try:
            from ..testmode.camera import SyntheticSource, WebcamSource
            from ..testmode.server import TestModeServer
        except ImportError as e:
            raise CalibrationError(f"Test mode needs extra packages ({e.name}). Run setup.bat again, or: "
                                   'pip install -e ".[testmode]"')
        synthetic = bool(msg.get("synthetic"))
        source = SyntheticSource() if synthetic else WebcamSource(int(msg.get("index") or 0))
        server = TestModeServer(source, nickname="synthetic" if synthetic else "webcam",
                                ws_port=DEFAULT_PORT, log=self.log)
        ready = asyncio.Event()
        self.testmode_task = asyncio.create_task(server.serve(ready))
        waiter = asyncio.create_task(ready.wait())
        done, _ = await asyncio.wait({waiter, self.testmode_task}, timeout=30,
                                     return_when=asyncio.FIRST_COMPLETED)
        if waiter not in done:
            waiter.cancel()
            err = None
            if self.testmode_task.done() and self.testmode_task.exception():
                err = self.testmode_task.exception()
            else:
                self.testmode_task.cancel()
            raise CalibrationError(f"Test mode failed to start: {err or 'timeout'}")
        self.testmode_info = {"synthetic": synthetic, "camera": source.info}
        await self.send_all({"type": "testmode", "running": True, **self.testmode_info})
        await self.connect("localhost", DEFAULT_PORT)

    async def stop_testmode(self) -> None:
        if self.target and self.target[0] == "localhost":
            await self.disconnect()
            self.target = None
        if self.testmode_task:
            self.testmode_task.cancel()
            with contextlib.suppress(BaseException):
                await self.testmode_task
            self.testmode_task = None
        await self.send_all({"type": "testmode", "running": False})
        self.log("Test mode stopped")

    # ---------- websocket session ----------
    async def _ws(self, ws) -> None:
        self.browsers.add(ws)
        try:
            await ws.send(json.dumps({"type": "hello", "version": __version__,
                                      "testmode": bool(self.testmode_task and not self.testmode_task.done()),
                                      "target": self.target}))
            await self.send_files()
            if self.wizard_step:  # page reloaded while the wizard waits
                await ws.send(json.dumps(self.wizard_step))
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                    await self.handle(msg)
                except CalibrationError as e:
                    await ws.send(json.dumps({"type": "error", "message": str(e)}))
                except Exception as e:
                    self.console(traceback.format_exc())
                    await ws.send(json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}))
        finally:
            self.browsers.discard(ws)

    async def serve(self, ready: asyncio.Event | None = None, open_browser: bool = False) -> None:
        async with serve(self._ws, self.listen, self.port, process_request=self._http, max_size=None) as srv:
            self.port = srv.sockets[0].getsockname()[1]
            url = f"http://localhost:{self.port}"
            self.console(f"PhotonVision Auto-Calibrator UI: {url}   (Ctrl+C to quit)")
            if open_browser:
                import webbrowser
                webbrowser.open(url)
            if ready:
                ready.set()
            try:
                await asyncio.Future()
            finally:
                if self.job and not self.job.done():
                    self.job.cancel()
                    with contextlib.suppress(BaseException):
                        await self.job
                await self.disconnect()
                if self.testmode_task:
                    self.testmode_task.cancel()
