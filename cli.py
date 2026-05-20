#!/usr/bin/env python3
"""CLI entry point for headless / scripted calibration runs."""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import yaml
from src.camera_client import PhotonVisionClient, WebcamClient
from src.optimizer import CalibrationOptimizer
from src.tag_detector import TagDetector
from src.utils.export import export_calibration
from src.utils.logging_setup import setup_logging


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="FRC Camera Calibration Tool (CLI)")
    sub = parser.add_subparsers(dest="mode", required=True)

    pv = sub.add_parser("photonvision", help="Calibrate via PhotonVision")
    pv.add_argument("--ip", required=True)
    pv.add_argument("--port", type=int, default=5800)
    pv.add_argument("--camera", type=int, default=0)

    sub.add_parser("test", help="Test Mode using local webcam")

    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default=".", help="Output directory for JSON export")
    args = parser.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)

    settle = config.get("optimization", {}).get("settle_delay_ms", 150)

    if args.mode == "photonvision":
        camera = PhotonVisionClient(settle_ms=settle)
        ok = camera.connect(ip=args.ip, port=args.port, camera_index=args.camera)
    else:
        camera = WebcamClient(settle_ms=settle)
        ok = camera.connect(index=0)

    if not ok:
        print("ERROR: Could not connect to camera.", file=sys.stderr)
        sys.exit(1)

    detector = TagDetector(
        tag_family=config.get("detection", {}).get("tag_family", "tag36h11"),
        min_decision_margin=config.get("detection", {}).get("min_decision_margin", 30),
        max_hamming=config.get("detection", {}).get("max_hamming", 0),
        weights=config.get("score_weights"),
    )
    optimizer = CalibrationOptimizer(config)

    def step_cb(i, params, score, _frame):
        exp, bright, gain = params
        print(f"  [{i+1:3d}] exp={exp:.1f} bright={bright:.1f} gain={gain:.1f}  score={score:.3f}")

    print("Starting calibration…")
    optimizer.run(camera, detector, callback=step_cb)

    exp, bright, gain, score = optimizer.best_params()
    print(f"\nBest: exposure={exp:.0f} ms, brightness={bright:.0f}, gain={gain:.0f}, score={score:.2f}")

    mode_str = args.mode
    path = export_calibration(
        best_params=(exp, bright, gain),
        score=score,
        score_history=optimizer.score_history(),
        num_iterations=len(optimizer.score_history()),
        mode=mode_str,
        camera_ip=getattr(args, "ip", ""),
        camera_index=getattr(args, "camera", 0),
        output_dir=args.output,
    )
    print(f"Exported: {path}")
    camera.close()


if __name__ == "__main__":
    main()
