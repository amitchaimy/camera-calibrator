"""Grab frames from a PhotonVision camera's MJPEG stream and compute simple image statistics.

PhotonVision serves each camera via cscore at http://<host>:<port>/stream.mjpg, with
inputStreamPort = raw camera image (what we want), outputStreamPort = annotated image.
"""

from __future__ import annotations

import asyncio
import http.client
import io
import statistics
import time
from dataclasses import dataclass

from PIL import Image, ImageStat

SOI, EOI = b"\xff\xd8", b"\xff\xd9"


@dataclass
class FrameStats:
    frames: int
    mean: float  # average gray level 0-255
    mean_std: float  # frame-to-frame std of the mean (noise of the measurement)
    contrast: float  # average in-frame std dev
    clipped_high_pct: float  # % pixels >= 250
    clipped_low_pct: float  # % pixels <= 5
    width: int
    height: int


def frame_stats_from_jpegs(jpegs: list[bytes]) -> FrameStats:
    means, stds, hi, lo = [], [], [], []
    w = h = 0
    for data in jpegs:
        try:
            img = Image.open(io.BytesIO(data)).convert("L")
        except Exception:
            continue
        w, h = img.size
        st = ImageStat.Stat(img)
        means.append(st.mean[0])
        stds.append(st.stddev[0])
        hist = img.histogram()
        n = w * h
        hi.append(100.0 * sum(hist[250:]) / n)
        lo.append(100.0 * sum(hist[:6]) / n)
    if not means:
        raise RuntimeError("no decodable frames received from the camera stream")
    return FrameStats(
        frames=len(means),
        mean=statistics.fmean(means),
        mean_std=statistics.pstdev(means) if len(means) > 1 else 0.0,
        contrast=statistics.fmean(stds),
        clipped_high_pct=statistics.fmean(hi),
        clipped_low_pct=statistics.fmean(lo),
        width=w,
        height=h,
    )


def grab_jpegs(host: str, port: int, count: int, *, discard: int = 2,
               timeout: float = 5.0, path: str = "/stream.mjpg") -> list[bytes]:
    """Blocking: read `discard + count` JPEG frames from an MJPEG stream, return the last `count`."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"stream {host}:{port}{path} returned HTTP {resp.status}")
        buf = b""
        frames: list[bytes] = []
        deadline = time.monotonic() + timeout + count  # generous for slow streams
        while len(frames) < discard + count:
            if time.monotonic() > deadline:
                raise TimeoutError(f"only got {len(frames)} frames from {host}:{port}")
            chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
            if not chunk:
                raise RuntimeError("camera stream closed")
            buf += chunk
            while True:
                s = buf.find(SOI)
                if s < 0:
                    buf = buf[-1:]
                    break
                e = buf.find(EOI, s + 2)
                if e < 0:
                    buf = buf[s:]
                    break
                frames.append(buf[s:e + 2])
                buf = buf[e + 2:]
        return frames[discard:discard + count]
    finally:
        conn.close()


async def measure_image(host: str, port: int, count: int = 6, discard: int = 2) -> FrameStats:
    jpegs = await asyncio.to_thread(grab_jpegs, host, port, count, discard=discard)
    return frame_stats_from_jpegs(jpegs)
