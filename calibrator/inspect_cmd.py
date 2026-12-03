"""`pv-autocal inspect`: read-only report of every camera, its real setting ranges and live FPS/latency."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from typing import Any

from .pv_client import PhotonVisionClient
from .ranges import apriltag_ranges, camera_ranges, current_video_mode

PIPELINE_TYPES = {-3: "Focus", -2: "Calibration", -1: "Driver mode", 0: "Reflective",
                  1: "Colored shape", 2: "AprilTag", 3: "Aruco", 4: "Object detection"}


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _table(rows: list[list[str]], header: list[str]) -> str:
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(len(header))]
    line = lambda r: "  " + "  ".join(c.ljust(w) for c, w in zip(r, widths))
    return "\n".join([line(header), line(["-" * w for w in widths]), *map(line, rows)])


def build_report(client: PhotonVisionClient, window_s: float) -> dict[str, Any]:
    cams = []
    for name, cam in client.cameras.items():
        ps = cam.get("currentPipelineSettings") or {}
        stats = client.live_stats(name, window_s)
        cams.append({
            "uniqueName": name,
            "nickname": cam.get("nickname"),
            "connected": cam.get("isConnected"),
            "csi": cam.get("isCSICamera"),
            "pipelineIndex": cam.get("currentPipelineIndex"),
            "pipelineType": PIPELINE_TYPES.get(ps.get("pipelineType"), ps.get("pipelineType")),
            "autoExposure": ps.get("cameraAutoExposure"),
            "autoWhiteBalance": ps.get("cameraAutoWhiteBalance"),
            "videoMode": current_video_mode(cam),
            "fpsLimit": cam.get("fpsLimit"),
            "inputStreamPort": cam.get("inputStreamPort"),
            "outputStreamPort": cam.get("outputStreamPort"),
            "cameraSettings": [asdict(r) for r in camera_ranges(cam)],
            "aprilTagSettings": [asdict(r) for r in apriltag_ranges(cam)],
            "live": asdict(stats) if stats else None,
        })
    return {"host": client.host, "metrics": client.metrics, "cameras": cams}


def render(report: dict[str, Any]) -> str:
    out = [f"PhotonVision @ {report['host']}"]
    m = report["metrics"]
    if m:
        out.append(f"  CPU {_fmt(m.get('cpuUtil'))}%  temp {_fmt(m.get('cpuTemp'))}C  "
                   f"RAM {_fmt(m.get('ramUtil'))}%  throttle: {_fmt(m.get('cpuThr'))}")
    if not report["cameras"]:
        out.append("  (no cameras configured)")
    for c in report["cameras"]:
        vm = c["videoMode"] or {}
        out.append("")
        out.append(f"Camera '{c['nickname']}'  [{c['uniqueName']}]  "
                   f"{'CSI' if c['csi'] else 'USB'}  connected={c['connected']}")
        out.append(f"  pipeline #{c['pipelineIndex']} ({c['pipelineType']})  "
                   f"mode {vm.get('width', '?')}x{vm.get('height', '?')} @ {vm.get('fps', '?')} fps "
                   f"{vm.get('pixelFormat', '')}  autoExposure={c['autoExposure']}")
        rows = []
        for r in c["cameraSettings"] + c["aprilTagSettings"]:
            if not r["supported"]:
                rng = "unsupported"
            else:
                rng = f"{_fmt(r['min'])} .. {_fmt(r['max'])}" + ("" if r["range_known"] else "  (probe)")
                if r["scale"] == "log":
                    rng += "  log"
            rows.append([r["label"], _fmt(r["current"]), rng, r["note"]])
        out.append(_table(rows, ["setting", "current", "range", "note"]))
        live = c["live"]
        if live:
            out.append(
                f"  live ({live['samples']} samples): fps avg {live['fps_mean']:.1f} / min {live['fps_min']:.1f}"
                f"   latency avg {live['latency_mean_ms']:.1f} ms / p95 {live['latency_p95_ms']:.1f} ms"
                f"   tags seen in {live['target_frames_pct']:.0f}% of samples {live['tag_ids'] or ''}"
            )
        else:
            out.append("  live: no results received (camera disconnected or pipeline not running?)")
    return "\n".join(out)


async def run_inspect(hosts: list[str], port: int, window_s: float, as_json: bool) -> int:
    reports, rc = [], 0
    for host in hosts:
        client = PhotonVisionClient(host, port)
        try:
            await client.connect()
            await asyncio.sleep(window_s)  # collect live results / metrics
            reports.append(build_report(client, window_s))
        except (OSError, asyncio.TimeoutError) as e:
            reports.append({"host": host, "error": f"could not connect: {e or type(e).__name__}"})
            rc = 1
        finally:
            await client.close()
    if as_json:
        print(json.dumps(reports, indent=2, default=str))
    else:
        print("\n\n".join(r["error"] if "error" in r else render(r) for r in reports))
    return rc
