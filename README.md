# pv-autocal — PhotonVision auto-calibrator

Runs on the driver-station laptop and talks to PhotonVision over the same websocket
the web UI uses (`ws://<coprocessor>:5800/websocket_data`), so it works on any board
(Pi, Rubik Pi, Orange Pi, ...) and any camera PhotonVision supports. See [PLAN.md](PLAN.md).

## Quick start (Windows, for everyone)

1. Install Python 3.10 or newer from python.org (tick **"Add python.exe to PATH"**).
2. Double-click **`setup.bat`** once. It needs internet the first time only.
3. Double-click **`Start Calibrator.bat`**. Your browser opens the calibrator.
4. Type the team number (e.g. `5987` → `10.59.87.11`) or the coprocessor's IP, and press **Connect**.
5. Pick a camera, put one tag close and one far away, enter their IDs and press **Start calibration**.
   With **Positions** set to 3 (the default), the page then asks you to move the tag twice (far, then a
   steep angle). The settings that work in the **worst** position are picked.
6. Check the recommended values. Press **Apply to PhotonVision**, or type the values in yourself.

No robot? In the UI, use **Test mode** to run with this computer's camera, or with a simulated one.

The UI runs entirely on the laptop (no internet needed at events). Every change is backed up first,
**Stop** puts the original settings back, and the History panel can restore any backup.
`pv-autocal ui --listen 0.0.0.0` lets other laptops on the same network open it.

## Setup for developers / command line

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev,testmode]"
```

Every UI action also exists as a command: `inspect`, `probe`, `calibrate`, `apply`, `restore`,
`testmode`, `ui`. See below.

## Phase 1: inspect (read-only, changes nothing)

```powershell
.venv\Scripts\pv-autocal inspect 10.TE.AM.11
```

This lists every camera with its **real** setting ranges (exposure min/max comes from the camera
itself, not 0-100), the AprilTag pipeline settings, live FPS/latency, which tags it sees, and
the board's CPU temperature and load. Add `--json` for machine-readable output, or `--seconds 10`
for a longer measurement. You can pass several hosts if you have more than one coprocessor.

## Phase 2: probe the real gain/brightness range (changes settings temporarily)

On USB cameras, PhotonVision's 0-100 gain is written raw to the sensor, so part of that range
often does nothing. `probe` finds the part that actually changes the image:

```powershell
.venv\Scripts\pv-autocal probe 10.TE.AM.11 --camera front --settings gain,brightness
```

- Point the camera at a **static, evenly lit** scene (no one walking in front of it).
- **Robot disabled.** It turns auto-exposure off and steps exposure and gain while it runs.
- It saves the current settings to `backups/` first, puts them back at the end (also on error
  or Ctrl+C), and checks that they were restored. Results are saved to `results/`.
- PhotonVision saves every change to disk. If the laptop dies mid-run, restore with:

```powershell
.venv\Scripts\pv-autocal restore backups\<file>.json
```

## Phase 3-4: calibrate (the main command)

```powershell
.venv\Scripts\pv-autocal calibrate 10.TE.AM.11 --camera front --tags 3,7
```

It tries about 50 combinations (around 4 minutes per camera): exposure on a log scale over the
camera's real range, gain (over the probed range if you ran `probe`), brightness, then the
AprilTag pipeline settings (decimate 1-2, threads, refine edges, blur, pose iterations, and decision
margin when `--tags` is given). Every trial is scored on detection rate, jitter, ambiguity, FPS
and latency, with hard limits: FPS >= 90% of the video mode's FPS, p95 latency <= 30 ms and
detection >= 98% for **every** tag (the far one too, not just the average). If a tag is missed at
the start, the camera settings are searched with the most sensitive detector settings (decimate 1,
no blur) and, if needed, exposure and gain together. If a tag can't be found at all, the report says
why (usually: too few pixels at this resolution). It then prints old -> recommended values and the before/after measurements.

- **Suggest-only by default**: original settings are restored at the end. Add `--apply` to keep
  the recommended values. Resolution / video mode is never changed.
- The active pipeline must be an **AprilTag** pipeline. Put 1-2 tags in view: one close and one
  **far** (the far one is the hard case). Keep the camera and tags still.
- `--tags` = the IDs you placed. Without it, any tag seen counts as expected and decision margin
  isn't tuned.
- Useful flags: `--no-pipeline`, `--seconds 5` (longer, steadier trials), `--max-latency 40`,
  `--min-fps-ratio 0.8`.
- Needs only the coprocessor + camera (uses PhotonVision's websocket, not NetworkTables/roboRIO).

### Several positions (wizard)

```powershell
.venv\Scripts\pv-autocal calibrate 10.TE.AM.11 --camera front --tags 3,7 --positions 3
```

One scene isn't the whole field. After the normal search, about 12 candidate settings are built around
the winner: shorter and longer exposure, more and less gain, decimate 1/2, the most sensitive
detector settings, and a lower decision margin. All of them are measured here, then you're asked to
move the tag or robot (far, steep angle, other lighting, close...) and they're measured again at each
position. The pick is the candidate whose **worst** position scores best. Type the tag IDs visible at
each position, or `done` to finish early. A position where no tag is seen is left out, with a warning.
About 1 minute per position.

## Test mode (no robot: your computer + a USB webcam)

`testmode` runs a local stand-in for PhotonVision that uses your webcam and WPILib's AprilTag
detector (the same one PhotonVision uses), speaking the same websocket/stream protocol. Every
other command works against it unchanged.

```powershell
.venv\Scripts\pip install -e ".[testmode]"
.venv\Scripts\pv-autocal testmode
```

Then in a second terminal:

```powershell
.venv\Scripts\pv-autocal inspect localhost
```

```powershell
.venv\Scripts\pv-autocal calibrate localhost --tags 7
```

- Watch the detections in a browser: http://localhost:1182/stream.mjpg
- Show a **36h11** tag to the camera: print one, or put it full-screen on your phone (turn the
  phone brightness down to avoid glare). Put one close and one farther away if you can.
- `--camera-index 1` picks another webcam. `--width 640 --height 480` gives a lower resolution.
  `--synthetic` uses a simulated camera with built-in tags (no webcam needed).
- Many **laptop cameras ignore exposure/gain/brightness** from software. The calibrator detects
  this ("has NO effect") and keeps those settings unchanged. The pipeline settings (decimate,
  threads, etc.) are still tuned. A USB webcam usually gives you real exposure control.
- Differences from real PhotonVision: there's no 3D pose (no camera calibration), so pose ambiguity
  is not measured and pose iterations does nothing. Latency is the processing time only. Yaw and
  pitch assume a 70 deg field of view.

## Checklist at robotics

1. Laptop on the robot network, robot **disabled**, PhotonVision UI working in a browser.
2. `pv-autocal inspect <ip>` and check the camera names, ranges and live FPS look right.
3. `pv-autocal probe <ip> --camera <name> --settings gain` (USB cameras), with a static scene.
4. `pv-autocal calibrate <ip> --camera <name> --tags <ids>`. Read the report.
5. If it looks good, run it again with `--apply`, or type the values into the UI.
6. If something goes wrong: `pv-autocal restore backups\<latest>.json`.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

The tests use a fake PhotonVision server (`tests/fake_pv.py`), so no robot is needed.
