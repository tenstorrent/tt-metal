#!/usr/bin/env python3
"""late932.py: full-resolution frame pairs for the look at a camera-motion cell (task 932).

  late932.py OUT_DIR LABEL OFF.mp4 ARM.mp4 F1,F2,... [LABEL OFF.mp4 ARM.mp4 F1,F2,... ...]

Writes OUT_DIR/late_<label>_f<N>.png per frame: the off arm on top, the arm below, uncropped and unscaled.
Run as `fasth3-cpu python late932.py ...`.
"""
import sys

import cv2
import numpy as np


def frames(path, wanted):
    cap, out, i = cv2.VideoCapture(path), {}, 0
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        if i in wanted:
            out[i] = f
        i += 1


out_dir, args = sys.argv[1], sys.argv[2:]
for label, off, arm, picks in zip(args[0::4], args[1::4], args[2::4], args[3::4]):
    wanted = {int(p) for p in picks.split(",")}
    a, b = frames(off, wanted), frames(arm, wanted)
    for n in sorted(wanted & a.keys() & b.keys()):
        bar = np.full((6, a[n].shape[1], 3), 255, np.uint8)
        cv2.imwrite(f"{out_dir}/late_{label}_f{n}.png", np.vstack([a[n], bar, b[n]]))
        print(f"late_{label}_f{n}.png")
