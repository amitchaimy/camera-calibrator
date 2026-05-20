"""Generate printable AprilTag 36h11 sheets for Test Mode calibration."""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np


def generate_tag(tag_id: int, cell_px: int = 60) -> np.ndarray:
    """Render an AprilTag 36h11 into a numpy image."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    # Tag is (10+2 border) = 12 cells for 36h11
    size_px = cell_px * 12
    tag_img = np.zeros((size_px, size_px), dtype=np.uint8)
    cv2.aruco.generateImageMarker(aruco_dict, tag_id, size_px, tag_img, 1)
    return tag_img


def main() -> None:
    out_dir = "assets"
    os.makedirs(out_dir, exist_ok=True)
    tag_ids = [0, 1, 6, 7]  # FRC field tag IDs
    for tid in tag_ids:
        img = generate_tag(tid, cell_px=80)
        path = os.path.join(out_dir, f"tag36h11_id{tid:02d}.png")
        cv2.imwrite(path, img)
        print(f"Written: {path}")
    print("Done. Print at 200mm x 200mm for FRC competition distances.")


if __name__ == "__main__":
    main()
