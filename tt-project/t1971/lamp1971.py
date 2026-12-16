#!/usr/bin/env python3
"""t1971: lamp row of a same-noise pair (message id 6745).

Mean luma of a box in the frame, right clip minus left clip, mean over a frame window, on raw clips, in grey levels,
plus the largest single-frame difference in that window (by size, with its sign and frame).

usage: lamp1971.py PAIRS.tsv [--box X0,X1,Y0,Y1] [--frames A,B]
PAIRS.tsv: left.mp4 <tab> right.mp4 <tab> tag. One JSON line a pair on stdout.
Default box: the lamp of task 1993's seed-44 read (x 1152-1248, y 288-384); default window: frames 40-70.
Run as: tt-project/harness/bin/fasth3-cpu python3 tt-project/t1971/lamp1971.py PAIRS.tsv
"""
import json
import subprocess
import sys

import numpy as np


def opt(name, default):
    return [int(v) for v in sys.argv[sys.argv.index(name) + 1].split(",")] if name in sys.argv else default


X0, X1, Y0, Y1 = opt("--box", [1152, 1248, 288, 384])
A, B = opt("--frames", [40, 70])


def box_luma(clip):
    """Mean grey level of the box per frame A..B (frames counted from 0)."""
    w, h = X1 - X0, Y1 - Y0
    vf = f"select='between(n,{A},{B})',crop={w}:{h}:{X0}:{Y0}"
    cmd = ["ffmpeg", "-v", "error", "-i", clip, "-vf", vf, "-vsync", "0", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float64)
    if len(y) != B - A + 1:
        raise SystemExit(f"{clip}: {len(y)} frames in {A}-{B}, expected {B - A + 1}")
    return y.mean(axis=(1, 2))


for line in open(sys.argv[1]):
    if not line.strip() or line.startswith("#"):
        continue
    left, right, tag = line.rstrip("\n").split("\t")[:3]
    a, b = box_luma(left), box_luma(right)
    d = b - a
    k = int(np.abs(d).argmax())
    print(json.dumps({
        "tag": tag, "box": [X0, X1, Y0, Y1], "frames": [A, B],
        "left_mean": round(float(a.mean()), 2), "right_mean": round(float(b.mean()), 2),
        "lamp_row": round(float(d.mean()), 2), "largest_frame_diff": round(float(d[k]), 2), "largest_at": A + k,
        "shows": bool(d.mean() >= 8.0),
    }), flush=True)
