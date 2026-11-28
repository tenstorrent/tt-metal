#!/usr/bin/env python3
"""swimtest.py IN.mp4 OUT.mp4 AMP_PX [PERIOD_FRAMES]: the clip with a synthetic swim added (validation of
bgstab.py): every pixel is displaced by a smooth field (about 150 px blobs) that oscillates with amplitude
AMP_PX and the given period (default 48 frames), so the picture wobbles without any camera motion."""
import sys

import cv2
import numpy as np

src, dst, amp = sys.argv[1], sys.argv[2], float(sys.argv[3])
period = float(sys.argv[4]) if len(sys.argv) > 4 else 48.0
cap = cv2.VideoCapture(src)
w, h = int(cap.get(3)), int(cap.get(4))
out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(5), (w, h))
rng = np.random.default_rng(0)


def field():
    f = cv2.resize(rng.standard_normal((h // 150 + 2, w // 150 + 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return f / np.abs(f).max()


ax, ay, px, py = field(), field(), field() * np.pi, field() * np.pi
gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
t = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    ph = 2 * np.pi * t / period
    out.write(cv2.remap(f, gx + amp * ax * np.sin(ph + px), gy + amp * ay * np.sin(ph + py), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    t += 1
out.release()
print(dst, t, "frames")
