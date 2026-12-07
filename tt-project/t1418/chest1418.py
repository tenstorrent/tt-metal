#!/usr/bin/env python3
"""chest1418.py START_PICTURE CLIP...: the detail figure of the chat's perframe.py (variance of the Laplacian of luma as a
share of the start picture's; the clip's Y plane read as stored, the picture cover-cropped and mapped to the clip's
range) in one window, BOX=x,y,w,h in 1344x768 units (default the chest fur 290,530,100,80), at frames 6, 12 and 24.
Reads only the first 25 frames. The luma row is the mean offset to the picture in the window (no still mask).
Rule: RULE-1418-ADDENDUM-FUR6-CHEST.txt. Prints the three lines fur6_1418.py reads."""
import json, math, os, subprocess, sys
import numpy as np
from PIL import Image

pic, clips = sys.argv[1], sys.argv[2:]
FR = [6, 12, 24]
BX, BY, BW, BH = [int(v) for v in os.environ.get("BOX", "290,530,100,80").split(",")]


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


for c in clips:
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_range",
                                   "-of", "json", c], capture_output=True, text=True).stdout)["streams"][0]
    w, h, full = int(s["width"]), int(s["height"]), s.get("color_range") == "pc"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", "extractplanes=y", "-frames:v", "25", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, stdin=subprocess.DEVNULL).stdout
    n = len(raw) // (w * h)
    Y = np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w).astype(np.float32)
    rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32)
    yp = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if not full:
        yp = 16 + yp * 219 / 255
    x0, x1, y0, y1 = BX * w // 1344, (BX + BW) * w // 1344, BY * h // 768, (BY + BH) * h // 768
    Y, yp = Y[:, y0:y1, x0:x1], yp[y0:y1, x0:x1]
    lp = lap(yp)
    print(c.split("/")[-1], "frames read", n, "window %d,%d,%d,%d" % (BX, BY, BW, BH))
    print("  frame :", " ".join("%5d" % f for f in FR if f < n))
    print("  detail:", " ".join("%5.2f" % (lap(Y[f]) / lp) for f in FR if f < n))
    print("  luma  :", " ".join("%+5.1f" % float((Y[f] - yp).mean()) for f in FR if f < n))
