#!/usr/bin/env python3
"""drift1554.py: is the against-the-first-frame gap of S a drift of the picture (darker, flatter, softer) or other content?

For each of the nine raw clips of task 1525, frames 0, 60, 120, 180, 242: luma mean, luma spread (contrast),
saturation (mean of max - min over R, G, B) and detail (mean |Laplacian| of luma), each as the frame's value and
as its ratio to frame 0. Also one sheet a seed (rows S, O, O2; columns frames 0, 120, 242) for the look.
Run as `fasth3-cpu python drift1554.py`. An extra reading beside RULE-1554's rows, not a verdict.
"""
import subprocess

import numpy as np
from PIL import Image

CLIP = "/home/smarton/fasth3/data/t1525/post-sc1/clips/flash%s-sc1s-n243-f6-t-s%d-raw.mp4"
OUT = "/home/smarton/fasth3/data/t1554/drift"
FRAMES, W, H = (0, 60, 120, 180, 242), 1344, 768


def frames(path):
    sel = "+".join("eq(n\\,%d)" % f for f in FRAMES)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vf", "select=" + sel, "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(len(FRAMES), H, W, 3).astype(np.float32)


def row(rgb):
    y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    lap = np.abs(4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]).mean()
    return y.mean(), y.std(), (rgb.max(-1) - rgb.min(-1)).mean(), lap


print("seed arm | at frames %s: luma mean | luma spread | saturation | detail ; then frame 242 over frame 0 (spread, saturation, detail) and luma 242 - 0" % (FRAMES,))
for seed in (43, 44, 45):
    sheet = Image.new("RGB", (3 * 448, 3 * 256))
    for r, arm in enumerate(("S", "O", "O2")):
        fr = frames(CLIP % (arm, seed))
        m = np.array([row(f) for f in fr])
        print("s%d %-2s | %s | %s | %s | %s ; %.3f %.3f %.3f %+.1f" % (
            seed, arm, " ".join("%5.1f" % v for v in m[:, 0]), " ".join("%4.1f" % v for v in m[:, 1]),
            " ".join("%4.1f" % v for v in m[:, 2]), " ".join("%4.2f" % v for v in m[:, 3]),
            m[-1, 1] / m[0, 1], m[-1, 2] / m[0, 2], m[-1, 3] / m[0, 3], m[-1, 0] - m[0, 0]), flush=True)
        for c, i in enumerate((0, 2, 4)):
            sheet.paste(Image.fromarray(fr[i].astype(np.uint8)).resize((448, 256), Image.LANCZOS), (c * 448, r * 256))
    sheet.save("%s/sheet-s%d.jpg" % (OUT, seed), quality=88)
