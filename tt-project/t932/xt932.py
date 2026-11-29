#!/usr/bin/env python3
"""xt932.py: a look at background stability under camera motion (task 932).

  xt932.py OUT_DIR LABEL DENSE.mp4 ARM.mp4 [LABEL DENSE.mp4 ARM.mp4 ...]

For each pair writes OUT_DIR/xt_<label>.png: for three picture rows (15%, 30%, 45% of the height) the row's
pixels over time (x across, time down, 3 px a frame), dense left and arm right. Under a steady pan or tracking
shot a background point draws a straight slanted line; a background that swims draws a wavy or broken one.
Run as `fasth3-cpu python xt932.py ...`.
"""
import sys

import cv2
import numpy as np

W = 672


def rows(path):
    cap, out = cv2.VideoCapture(path), None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (W, round(f.shape[0] * W / f.shape[1])), interpolation=cv2.INTER_AREA)
        ys = [round(f.shape[0] * p) for p in (0.15, 0.30, 0.45)]
        out = out or [[] for _ in ys]
        for o, y in zip(out, ys):
            o.append(f[y])
    return [np.repeat(np.stack(o), 3, axis=0) for o in out]


out_dir, args = sys.argv[1], sys.argv[2:]
for label, dense, arm in zip(args[0::3], args[1::3], args[2::3]):
    d, a = rows(dense), rows(arm)
    gap = np.full((8, 2 * W + 8, 3), 255, np.uint8)
    parts = []
    for x, y in zip(d, a):
        n = min(len(x), len(y))
        parts += [np.hstack([x[:n], np.full((n, 8, 3), 255, np.uint8), y[:n]]), gap]
    cv2.imwrite(f"{out_dir}/xt_{label}.png", np.vstack(parts[:-1]))
    print(label, "frames", len(d[0]) // 3, len(a[0]) // 3)
