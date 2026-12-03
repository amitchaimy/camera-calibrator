from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .errors import CalibrationError
from .inspect_cmd import run_inspect
from .probe import run_probe
from .pv_client import DEFAULT_PORT
from .safety import apply_results_file, restore_from_backup
from .search import SearchConfig, run_calibrate


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pv-autocal", description="PhotonVision auto-calibrator")
    sub = p.add_subparsers(dest="cmd", required=True)

    ins = sub.add_parser("inspect", help="read-only: list cameras, real setting ranges, live FPS/latency")
    ins.add_argument("hosts", nargs="*", default=["photonvision.local"],
                     help="PhotonVision coprocessor host(s)/IP(s), e.g. 10.TE.AM.11 (default photonvision.local)")
    ins.add_argument("--port", type=int, default=DEFAULT_PORT)
    ins.add_argument("--seconds", type=float, default=3.0, help="how long to collect live stats")
    ins.add_argument("--json", action="store_true", help="print raw JSON report")

    pr = sub.add_parser("probe", help="find the range where gain/brightness actually change the image "
                                      "(changes settings temporarily, always restores them)")
    pr.add_argument("host", help="PhotonVision coprocessor host/IP")
    pr.add_argument("--camera", help="camera nickname or unique name (needed if more than one)")
    pr.add_argument("--settings", default="gain", help="comma list: gain,brightness (default gain)")
    pr.add_argument("--settle", type=float, default=0.6, help="seconds to wait after each change")
    pr.add_argument("--port", type=int, default=DEFAULT_PORT)

    ca = sub.add_parser("calibrate", help="search for the best camera + AprilTag pipeline settings "
                                          "(suggest-only unless --apply)")
    ca.add_argument("host", help="PhotonVision coprocessor host/IP")
    ca.add_argument("--camera", help="camera nickname or unique name (default: all cameras)")
    ca.add_argument("--tags", help="comma list of tag IDs that are in view, e.g. 3,7 "
                                   "(enables false-positive check and decision-margin tuning)")
    ca.add_argument("--apply", action="store_true", help="write the recommended settings to PhotonVision")
    ca.add_argument("--no-pipeline", action="store_true", help="only tune camera settings")
    ca.add_argument("--seconds", type=float, default=3.0, help="measurement time per trial")
    ca.add_argument("--settle", type=float, default=1.0, help="wait after each change")
    ca.add_argument("--min-fps-ratio", type=float, default=0.9, help="required FPS / video mode FPS")
    ca.add_argument("--max-latency", type=float, default=30.0, help="max p95 latency in ms")
    ca.add_argument("--min-detect", type=float, default=0.98, help="required detection rate 0-1")
    ca.add_argument("--positions", type=int, default=1,
                    help="multi-position wizard: after the search, check the best candidates at N "
                         "positions (far, angled, other light...) and pick what works in the worst one")
    ca.add_argument("--port", type=int, default=DEFAULT_PORT)

    tm = sub.add_parser("testmode", help="run a local PhotonVision stand-in with this computer's USB "
                                         "camera, then point the other commands at localhost")
    tm.add_argument("--camera-index", type=int, default=0, help="which USB camera (0 = first)")
    tm.add_argument("--synthetic", action="store_true", help="no webcam: use a simulated camera with AprilTags")
    tm.add_argument("--width", type=int, help="requested width (default: camera default)")
    tm.add_argument("--height", type=int)
    tm.add_argument("--fps", type=int)
    tm.add_argument("--port", type=int, default=DEFAULT_PORT, help="websocket port (default 5800)")

    rs = sub.add_parser("restore", help="write back settings from a backups/*.json file")
    rs.add_argument("backup", type=Path)
    rs.add_argument("--host", help="override host stored in the backup")
    rs.add_argument("--port", type=int)

    ap = sub.add_parser("apply", help="write the recommended settings from a results/*_calibration.json")
    ap.add_argument("results", type=Path)

    ui = sub.add_parser("ui", help="open the web UI (recommended)")
    ui.add_argument("--port", type=int, default=8770)
    ui.add_argument("--listen", default="127.0.0.1",
                    help="address to listen on; 0.0.0.0 lets other computers on the network use it")
    ui.add_argument("--no-browser", action="store_true", help="don't open a browser window")

    args = p.parse_args(argv)
    try:
        if args.cmd == "ui":
            from .ui.server import UIServer
            asyncio.run(UIServer(args.listen, args.port).serve(open_browser=not args.no_browser))
            return 0
        if args.cmd == "apply":
            return asyncio.run(apply_results_file(args.results))
        if args.cmd == "inspect":
            return asyncio.run(run_inspect(args.hosts, args.port, args.seconds, args.json))
        if args.cmd == "probe":
            keys = [k.strip() for k in args.settings.split(",") if k.strip()]
            return asyncio.run(run_probe(args.host, args.port, args.camera, keys, args.settle))
        if args.cmd == "calibrate":
            tags = {int(t) for t in args.tags.split(",") if t.strip()} if args.tags else None
            cfg = SearchConfig(settle_s=args.settle, duration_s=args.seconds, expected_tags=tags,
                               tune_pipeline=not args.no_pipeline, fps_ratio=args.min_fps_ratio,
                               max_latency_ms=args.max_latency, min_detect_rate=args.min_detect,
                               positions=max(1, args.positions))
            return asyncio.run(run_calibrate(args.host, args.port, args.camera, cfg, args.apply))
        if args.cmd == "testmode":
            return run_testmode(args)
        if args.cmd == "restore":
            return asyncio.run(restore_from_backup(args.backup, args.host, args.port))
    except CalibrationError as e:
        print(f"Error: {e}")
        return 1
    except (OSError, asyncio.TimeoutError) as e:
        print(f"Could not reach PhotonVision: {e or type(e).__name__}")
        return 1
    except KeyboardInterrupt:
        print("Interrupted.")
        return 130
    return 2


def run_testmode(args) -> int:
    try:
        from .testmode.camera import SyntheticSource, WebcamSource
        from .testmode.server import TestModeServer
    except ImportError as e:
        print(f"Test mode needs extra packages ({e.name}). Install them with:\n"
              '    .venv\\Scripts\\pip install -e ".[testmode]"')
        return 1
    if args.synthetic:
        source, nick = SyntheticSource(), "synthetic"
    else:
        source, nick = WebcamSource(args.camera_index, args.width, args.height, args.fps), "webcam"
    server = TestModeServer(source, nickname=nick, ws_port=args.port)
    try:
        asyncio.run(server.serve())
    except RuntimeError as e:
        print(f"Test mode failed: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
