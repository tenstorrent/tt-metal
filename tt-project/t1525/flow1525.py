#!/usr/bin/env python3
"""flow1525.py: a frame-by-frame second reading beside bgstab's stride-12 swim, for the pairs where bgstab reads
outliers on the repeating brick. Per clip (raw I420 1344x768 luma): DIS flow from each frame to the next (a step of
5-10 px, far under a brick), a RANSAC affine camera fit on a grid of that flow, and what is left of the flow after
the camera, averaged over 32 px windows like bgstab, in px a frame. No verdict is read from it.
  flow1525.py <out.json> <label>=<clip.yuv> ...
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
            yield np.frombuffer(b, np.uint8, W * H).reshape(H, W)


def main():
    out, rows = sys.argv[1], {}
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ys, xs = np.mgrid[16:H:16, 16:W:16]
    grid = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        prev, swim, cam, inl = None, [], [], []
        for fr in frames(path):
            if prev is not None:
                fl = dis.calc(prev, fr, None)
                g = fl[ys.ravel(), xs.ravel()]
                m, mask = cv2.estimateAffine2D(grid, grid + g, method=cv2.RANSAC, ransacReprojThreshold=1.0)
                px = m[0, 0] * xx + m[0, 1] * yy + m[0, 2] - xx
                py = m[1, 0] * xx + m[1, 1] * yy + m[1, 2] - yy
                res = cv2.blur(np.dstack([fl[..., 0] - px, fl[..., 1] - py]), (32, 32))
                mag = np.hypot(res[..., 0], res[..., 1])[32:-32, 32:-32]
                swim.append(round(float(mag.mean()), 4)); cam.append(round(float(np.hypot(m[0, 2], m[1, 2])), 3)); inl.append(round(float(mask.mean()), 3))
            prev = fr
        s = np.array(swim)
        rows[label] = {"swim1": swim, "cam": cam, "inliers": inl}
        print(label, "pairs", len(s), "swim1 mean %.4f p95 %.4f max %.3f at f%d" % (s.mean(), np.percentile(s, 95), s.max(), int(s.argmax()) + 1),
              "mean f180-226 %.4f" % s[179:226].mean(), "inliers min %.2f" % min(inl), flush=True)
    json.dump(rows, open(out, "w"))


main()
