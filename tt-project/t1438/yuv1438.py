#!/usr/bin/env python
"""Task 1438: lossless RGB frames to the raw layout a device job keeps (planar yuv420p, BT.601 limited range, uint8:
per frame Y, then U and V at half size), with the arithmetic of the device driver's own host conversion
(tt-project/t1205/drive_t1205.py:77-78 and 207-211), so pulse1432.py reads a reference clip as it reads its device twin.

  yuv1438.py FRAMES_DIR OUT.yuv      FRAMES_DIR holds 0000.png, 0001.png, ...
"""
import os
import sys
from pathlib import Path

import numpy as np

M601 = np.array([[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]]) / 255.0
O601 = np.array([16.0, 128.0, 128.0])


def frame_yuv(image):
    rgb = np.asarray(image.convert("RGB"), np.float64)
    height, width = rgb.shape[:2]
    yuv = rgb @ M601.T + O601
    planes = [yuv[..., 0]] + [yuv[..., i].reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3)) for i in (1, 2)]
    return np.concatenate([np.clip(np.rint(x), 0, 255).astype(np.uint8).ravel() for x in planes])


def write_yuv(images, path):
    """Written beside its place and renamed, so a file under this name is always whole. Returns the frame count."""
    count = 0
    with open(f"{path}.tmp", "wb") as f:
        for image in images:
            f.write(frame_yuv(image).tobytes())
            count += 1
    os.replace(f"{path}.tmp", path)
    return count


if __name__ == "__main__":
    from PIL import Image

    frames = sorted(Path(sys.argv[1]).glob("[0-9]*.png"))
    print(f"{write_yuv((Image.open(p) for p in frames), sys.argv[2])} frames -> {sys.argv[2]}")
