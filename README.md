# FRC Camera Calibration Tool

Standalone desktop/CLI application that connects to a **PhotonVision**-enabled camera, detects **AprilTag 36h11** tags, and automatically optimises `exposure`, `brightness`, and `gain` for maximum detection reliability using **Bayesian Optimisation**.

A **Test Mode** lets you iterate on calibration logic using your laptop's webcam — no robot hardware required.

---

## Quick start

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3a. Launch the GUI
python run.py

# 3b. Or use the CLI (PhotonVision mode)
python cli.py photonvision --ip 10.TE.AM.11 --port 5800 --camera 0

# 3c. CLI — Test Mode (local webcam)
python cli.py test
```

---

## Project structure

```
frc-cam-calibrator/
├── run.py                  # GUI entry point
├── cli.py                  # CLI entry point
├── config.yaml             # Tunable defaults (weights, iteration count, settle delay)
├── requirements.txt
├── src/
│   ├── camera_client.py    # PhotonVisionClient + WebcamClient
│   ├── tag_detector.py     # AprilTag detection + scoring
│   ├── optimizer.py        # Bayesian Optimisation loop
│   ├── app.py              # PyQt6 main window
│   ├── widgets/
│   │   ├── preview_widget.py
│   │   ├── param_sliders.py
│   │   └── score_chart.py
│   └── utils/
│       ├── logging_setup.py
│       └── export.py
├── tests/
│   ├── test_detector.py
│   ├── test_optimizer.py
│   └── test_camera_client.py
├── assets/                 # AprilTag sample images
└── scripts/
    └── generate_test_tags.py  # Generate printable tag sheets
```

---

## Operating modes

### PhotonVision mode (production)
Connect to a running PhotonVision instance on the robot's network.  
Supply the IP address, port (default `5800`), and select the camera in the dropdown.

### Test Mode (local webcam)
Uses `OpenCV VideoCapture(0)` — no robot hardware needed.  
Display an AprilTag (36h11, ID 0 or 1) on a phone screen or print one from `assets/`.

> **Tip:** Run `python scripts/generate_test_tags.py` to generate printable PNG tags.

---

## Optimisation algorithm

| Phase | Iterations | Method |
|-------|-----------|--------|
| Warm-up | 1–10 | Latin Hypercube Sampling |
| BO Exploration | 11–40 | Gaussian Process + UCB acquisition |
| Local Refinement | 41–55 | Nelder-Mead simplex |
| Verification | 56–60 | Re-score top-3 candidates ×3 |

Detection score formula:
```
S = 10·num_tags + 2·mean_sharpness + 0.5·min_tag_area_fraction
```

---

## Parameter search space

| Parameter | Min | Max | Step |
|-----------|-----|-----|------|
| Exposure (ms) | 1 | 33 | 1 |
| Brightness | 0 | 100 | 5 |
| Gain | 0 | 100 | 5 |

---

## Export format

Results are exported as `calibration_YYYYMMDD_HHMMSS.json`:

```json
{
  "calibration_tool_version": "1.0",
  "timestamp": "2025-02-14T18:30:00Z",
  "camera_mode": "photonvision",
  "best_params": { "exposure_ms": 7, "brightness": 40, "gain": 55 },
  "detection_score": 28.7,
  "optimizer_iterations": 58,
  "score_history": [3.1, 5.4, 12.0, "..."]
}
```

---

## Running tests

```bash
pytest tests/ -v
```

---

## PhotonVision REST API endpoints used

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/version` | GET | Verify connection |
| `/api/cameras` | GET | List available cameras |
| `/api/settings/camera` | POST | Apply exposure/brightness/gain |
| `/camera/{index}/stream` | GET (MJPEG) | Live frame stream |
