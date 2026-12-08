#!/usr/bin/env python3
"""camcheck1525.py: is a swim outlier of bgstab (stride 12) a jump in the picture or a mis-fit of the measure?
Per clip (raw I420 1344x768): the global shift of each frame against the one before (phase correlation on luma),
and the mean |dY| left after that shift. A jump in the picture shows as a spike in either series.
  camcheck1525.py <out.json> <label>=<clip.yuv> ...
"""
import json
import sys

import cv2
import numpy as np

W, H = 1344, 768


def frames(path):
    n = W * H * 3 // 2
    with open(path, "rb") as f:
        while True:
            b = f.read(n)
            if len(b) < n:
                return
            yield np.frombuffer(b, np.uint8, W * H).reshape(H, W).astype(np.float32)


def main():
    out, rows = sys.argv[1], {}
    win = cv2.createHanningWindow((W, H), cv2.CV_32F)
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        prev, dx, dy, resp, left = None, [], [], [], []
        for fr in frames(path):
            if prev is not None:
                (sx, sy), r = cv2.phaseCorrelate(prev, fr, win)
                m = np.float32([[1, 0, -sx], [0, 1, -sy]])
                back = cv2.warpAffine(fr, m, (W, H), flags=cv2.INTER_LINEAR)
                c = slice(64, H - 64), slice(160, W - 160)
                dx.append(round(float(sx), 3)); dy.append(round(float(sy), 3)); resp.append(round(float(r), 3))
                left.append(round(float(np.abs(back[c] - prev[c]).mean()), 3))
            prev = fr
        ddx = np.abs(np.diff(dx))
        rows[label] = {"dx": dx, "dy": dy, "resp": resp, "left": left}
        print(label, "frames", len(dx) + 1, "dx mean %.2f min %.2f max %.2f" % (np.mean(dx), np.min(dx), np.max(dx)),
              "max |ddx| %.2f at f%d" % (ddx.max(), int(ddx.argmax()) + 1), "left mean %.2f max %.2f at f%d" % (np.mean(left), np.max(left), int(np.argmax(left)) + 1),
              "resp min %.2f" % np.min(resp), flush=True)
    json.dump(rows, open(out, "w"))


main()
