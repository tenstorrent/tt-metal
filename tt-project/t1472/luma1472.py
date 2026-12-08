#!/usr/bin/env python3
"""luma1472.py FIRST.png LAST.png LABEL=CLIP ...: the clip-start luma of task 1472 (rule line c, stage X) and the last frame.
CLIP is an .mp4 (Y plane read as stored) or a lossless .yuv (yuv420p 1344x768). Per clip one JSON line:
  first[f] = mean over the frame less a 16 px border of (Y of frame f - Y of the start picture), frames 0, 8, 24, 120
             (all pixels; at frame 0 the frame is the start picture, later frames move, so the still-pixel
             figure is the one to read there);
  still[f] = the same on perframe.py's still pixels (|frame 24 - frame 8| < 3 in a 5x5 mean);
  last     = mean (Y of the last frame - Y of the last picture), all pixels less the border.
The picture's Y is BT.601 limited range from its RGB, as perframe.py makes it. Run with python -I through fasth3-cpu."""
import json
import subprocess
import sys

import numpy as np
from PIL import Image

W, H, M = 1344, 768, 16
FR = (0, 8, 24, 120)


def pic_y(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    assert rgb.shape[:2] == (H, W), rgb.shape
    return 16 + (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 219 / 255


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def frames(clip):
    if clip.endswith(".yuv"):
        v = np.memmap(clip, np.uint8, "r").reshape(-1, H * 3 // 2, W)
        return v[:, :H]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", clip, "-vf", "extractplanes=y", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def main():
    p0, p1 = pic_y(sys.argv[1])[M:-M, M:-M], pic_y(sys.argv[2])[M:-M, M:-M]
    for it in sys.argv[3:]:
        label, clip = it.split("=", 1)
        Y = frames(clip)
        n = Y.shape[0]
        g = lambda f: Y[f, M:-M, M:-M].astype(np.float64)  # noqa: E731
        still = np.abs(blur(g(24)) - blur(g(8))) < 3
        rec = {"clip": label, "frames": int(n), "still_share": round(float(still.mean()), 3),
               "first": {str(f): round(float((g(f) - p0).mean()), 2) for f in FR},
               "still": {str(f): round(float((g(f) - p0)[still].mean()), 2) for f in FR},
               "last": round(float((g(n - 1) - p1).mean()), 2), "last_frame": int(n - 1),
               "picture_mean": round(float(p0.mean()), 2), "last_picture_mean": round(float(p1.mean()), 2)}
        print("LUMA " + json.dumps(rec), flush=True)


main()
