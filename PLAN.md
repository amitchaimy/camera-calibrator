# Auto-calibrator plan

## Decisions (agreed)
- Python, runs on the driver-station laptop.
- Default is **suggest only**; `--apply` writes values to PhotonVision.
- Constraints: FPS >= 90% of the video mode's FPS, latency <= 30 ms, detection rate >= ~98%.
- Tune camera settings (exposure, gain, brightness, AWB) **and AprilTag pipeline settings**
  (decimate, blur, threads, decision margin, pose iterations, refine edges).
  **Resolution / video mode is NOT changed.**

## PhotonVision API (checked against v2026.3.4 source)
- Websocket `ws://host:5800/websocket_data`, msgpack binary frames.
- On connect: `{"cameraSettings": [...], "settings": {...}}`. Each camera has
  `minExposureRaw/maxExposureRaw`, `minWhiteBalanceTemp/maxWhiteBalanceTemp`, `videoFormatList`,
  `currentPipelineSettings`, `isCSICamera`, `inputStreamPort/outputStreamPort`.
- Live: `updatePipelineResult` at 10 Hz per camera (`fps`, `latency`, `targets[]` with
  `fiducialId`, `ambiguity`, `area`...), `metrics` (`cpuTemp`, `cpuUtil`, `cpuThr`...).
- Write: `{"changePipelineSetting": {"cameraUniqueName": ..., key: value}}` -> active pipeline.
- Ranges:
  - Exposure: camera-specific. USB = V4L2 units, CSI = microseconds. Search on a log scale.
  - Gain: UI 0-100, but on **USB it is written raw to the sensor**, so the useful range must be
    probed (set and watch image/margin response for a plateau). CSI: 0-100 -> 1x-10x. -1 = unsupported.
  - Brightness 0-100 (rescaled by PV). AWB red/blue 0-100, -1 = unsupported.
  - AprilTag: decimate 1-8, blur 0-5, threads 1-8, decisionMargin 0-250, numIterations 0-500.
- Note: OV9281/OV9782/OV2311 quirk — PV toggles auto-exposure with 2 s sleeps when switching to
  manual, so allow a long settle after toggling auto-exposure.

## Phases
0. Verify API ✅
1. Read-only `inspect` ✅
2. Safe writes ✅ — backup file + restore on exit/error/Ctrl+C, verified by re-reading settings on
   a fresh connection (the server echoes `mutatePipelineSettings` only to OTHER clients, without
   camera name). Java-type coercion (int fields reject floats). Auto-mode keys sent last.
   `probe` finds the effective gain/brightness range from MJPEG image brightness.
3. Measurement trial ✅ — websocket results only (works without roboRIO): FPS, p95 latency,
   per-sample tag sets -> detection rate + false positives, yaw/pitch jitter, ambiguity; MJPEG
   clipping. Note: decision margin itself is NOT exposed by PhotonVision (websocket or NT).
4. Search ✅ — staged coordinate search with an incumbent bias (a new value must win by > 1
   point), final confirmation run, before/after report, `--apply`. Possible later: optuna.
T. Test mode ✅ — `pv-autocal testmode`: local PhotonVision stand-in (same websocket/MJPEG
   protocol, Java-type checks) with a USB webcam or synthetic camera, using WPILib's AprilTag
   detector (robotpy-apriltag; pupil-apriltags' Windows wheel is missing pthreadVC2.dll).
   The calibrator now detects camera settings that the camera ignores, and re-measures a failed
   confirmation run once.
5. **Done:** wizard (`--positions N` / Positions in the UI). Candidates around the 1-scene winner are measured at
   every position (far, angled, other light, close), and the pick is max-min (best worst position).
   Also done: decimate limited to 1-2, worst-tag detection target, search with sensitive detector
   settings when a tag is missed, and advice when a tag can't be found.
6. Final validation with all cameras running together.
