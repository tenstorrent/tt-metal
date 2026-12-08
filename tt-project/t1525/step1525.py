#!/usr/bin/env python3
"""step1525.py: a second method and a still for the doubled camera step camcheck1525.py reads once every 24 frames.
Per clip (raw I420 1344x768 luma) and frame range a..b: a 320x320 patch from the middle of frame t is found again in
frame t+1 by normalised template matching (dx, dy, score), and the same 640x96 crop of every frame is stacked into one
strip, one row per frame, so the eye sees the brick joints step sideways by row.
  step1525.py <out dir> <a> <b> <label>=<clip.yuv> ...
"""
import os
import sys

import cv2
import numpy as np

W, H = 1344, 768


def frame(f, t):
    f.seek(t * (W * H * 3 // 2))
    return np.frombuffer(f.read(W * H), np.uint8).reshape(H, W)


def main():
    out, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    y0, x0, s = 224, 512, 320
    for arg in sys.argv[4:]:
        label, path = arg.split("=", 1)
        rows, strip = [], []
        with open(path, "rb") as f:
            for t in range(a, b + 1):
                cur = frame(f, t)
                crop = cv2.cvtColor(cur[300:396, 352:992].copy(), cv2.COLOR_GRAY2BGR)
                cv2.putText(crop, "f%d" % t, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                strip.append(crop)
                if t < b:
                    nxt = frame(f, t + 1)
                    r = cv2.matchTemplate(nxt[y0 - 32:y0 + s + 32, x0 - 96:x0 + s + 96], cur[y0:y0 + s, x0:x0 + s], cv2.TM_CCOEFF_NORMED)
                    _, sc, _, loc = cv2.minMaxLoc(r)
                    rows.append("f%d>f%d dx %+d dy %+d score %.3f" % (t, t + 1, loc[0] - 96, loc[1] - 32, sc))
        cv2.imwrite(os.path.join(out, "step-%s-f%d-%d.jpg" % (label, a, b)), np.vstack(strip), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(label, "; ".join(rows))


main()
