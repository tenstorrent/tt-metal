#!/usr/bin/env python3
"""bg951.py: what the static background does in the eros243f4 clips (task 951, user msg 1532).

The clips are text jobs: a fox walks to the camera, the camera tracks back, a pine forest stands behind. For
each arm and seed this takes the forest left and right of the fox, measures the motion between neighbouring
frames (dense optical flow on textured pixels), fits one camera motion (affine) to it and reports what is left:
the part of the background's motion that is not the camera's. A background that swims leaves more.
It also writes one x-t image a seed (the tree-top band averaged to one row a frame, time downwards, the arms
stacked with the default on top): a rigid background draws smooth lines, a swimming one wavy lines.
A first look only: the verdict measure is the background-stability task's (#990).

usage: fasth3-cpu python_env/bin/python -I tt-project/t875/bg951.py
"""
import json
from pathlib import Path

import cv2
import numpy as np

R = Path("/home/smarton/fasth3/data/t875")
IMG = Path("/home/smarton/fasth3/private/lowres-5seed-sheet/img")
ARMS = ["f4_k0", "f4_k2s23", "f4_k3s23"]
W, H = 672, 384  # half size for the flow; numbers are reported in full-size pixels (x2)
Y0, Y1 = int(0.08 * H), int(0.58 * H)  # the forest band
SIDE = np.zeros((Y1 - Y0, W), bool)
SIDE[:, : int(0.22 * W)] = SIDE[:, int(0.72 * W) :] = True  # left and right of the fox and its breath


def clip_stats(path):
    cap = cv2.VideoCapture(str(path))
    prev, rows, left, cam = None, [], [], []
    ys, xs = np.mgrid[0 : Y1 - Y0, 0:W].astype(np.float32)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rows.append(gray[int(0.15 * gray.shape[0]) : int(0.25 * gray.shape[0])].mean(0))
        band = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)[Y0:Y1]
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, band, None, 0.5, 3, 21, 3, 5, 1.1, 0)
            grad = np.hypot(cv2.Sobel(prev, cv2.CV_32F, 1, 0), cv2.Sobel(prev, cv2.CV_32F, 0, 1))
            pick = SIDE & (grad > 40)
            a = np.stack([xs[pick], ys[pick], np.ones(pick.sum(), np.float32)], 1)
            f = flow[pick]
            for _ in range(2):  # fit, drop the worst fifth (the fox's tail, steam), fit again
                coef = np.linalg.lstsq(a, f, rcond=None)[0]
                res = np.hypot(*(f - a @ coef).T)
                keep = res <= np.quantile(res, 0.8)
                a, f = a[keep], f[keep]
            res = np.hypot(*(flow[pick] - np.stack([xs[pick], ys[pick], np.ones(pick.sum(), np.float32)], 1) @ coef).T)
            left.append((np.median(res), np.quantile(res, 0.9)))
            cam.append(np.hypot(*(flow[pick].mean(0))))
        prev = band
    left = 2 * np.array(left)
    return {
        "frames": len(rows),
        "camera_px": round(2 * float(np.mean(cam)), 3),
        "left_median_px": round(float(left[:, 0].mean()), 3),
        "left_p90_px": round(float(left[:, 1].mean()), 3),
        "worst_frame_p90_px": round(float(left[:, 1].max()), 3),
    }, np.array(rows)


out = []
for seed in range(5):
    strips = []
    for arm in ARMS:
        stats, rows = clip_stats(R / "out/eros243f4" / f"{arm}_s{seed}.mp4")
        out.append({"arm": arm, "seed": seed, **stats})
        print(json.dumps(out[-1]), flush=True)
        strips += [rows, np.full((6, rows.shape[1]), 255.0)]
    cv2.imwrite(str(IMG / f"eros243f4_s{seed}_xt.png"), np.vstack(strips[:-1]).astype(np.uint8))
lines = ["background motion left after the camera's, full-size pixels a frame, mean of the frame pairs (5 seeds)"]
for arm in ARMS:
    mine = [o for o in out if o["arm"] == arm]
    mean = {k: np.mean([o[k] for o in mine]) for k in ("camera_px", "left_median_px", "left_p90_px", "worst_frame_p90_px")}
    lines.append(f"  {arm:9s} " + "  ".join(f"{k} {v:.3f}" for k, v in mean.items()))
    lines.append("            by seed, left_p90_px: " + " ".join(f"{o['left_p90_px']:.3f}" for o in mine))
(R / "bg951-eros243f4.txt").write_text("\n".join(lines) + "\n")
(R / "bg951-eros243f4.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
print("\n".join(lines))
