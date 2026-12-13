#!/usr/bin/env python
"""t1795: the anchored frames of the recorded clips (task 1524) against their pictures, as a tone line.

A range mismatch on the way in shows as a slope (0.859 or 1.164) of frame Y against picture luma, a gamma mismatch as
a bend (unequal offsets in the dark, middle and bright thirds); a plain offset shows as slope 1.  No model, no device.

usage: frames1795.py      (numpy and PIL only; run it through fasth3-cpu)
"""
import json
import os

import numpy as np
from PIL import Image

D = "/home/smarton/fasth3/data/t1524"
OUT = "/home/smarton/fasth3/data/ref-colour/frames1795.json"
H, W = 768, 1344
ARMS = {
    "lx-fl": "LightX2V, plain first + last (fl2va route)",
    "lxr-fl": "LightX2V, reference route, first + last only",
    "lxr-rfl": "LightX2V, reference route, sheet + first + last",
    "hfr-fl": "HyperFlow 8, reference route, first + last only",
    "hfr-rfl": "HyperFlow 8, reference route, sheet + first + last",
}


def tv_luma(path):  # the picture's BT.601 luma on the clip's Y scale, as the read scripts map it
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.float64)
    return 16 + (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 219 / 255


def blocks(a, n=16):
    return a.reshape(H // n, n, W // n, n).mean(axis=(1, 3)).ravel()


def tone(frame_y, pic_y):
    x, y = blocks(pic_y), blocks(frame_y.astype(np.float64))
    slope, icpt = np.polyfit(x, y, 1)
    lo, hi = np.percentile(x, [33.3, 66.7])
    third = lambda m: round(float((y[m] - x[m]).mean()), 2)  # noqa: E731
    return {
        "mean_diff": round(float(frame_y.mean() - pic_y.mean()), 3),
        "slope": round(float(slope), 4),
        "intercept": round(float(icpt), 2),
        "r": round(float(np.corrcoef(x, y)[0, 1]), 4),
        "diff_dark_mid_bright_thirds": [third(x <= lo), third((x > lo) & (x <= hi)), third(x > hi)],
        "std_ratio": round(float(y.std() / x.std()), 4),
    }


res = {"what": "frame Y against the picture's luma on 16x16 block means; slope 1 = no range step, equal thirds = no gamma step",
       "expected_if_limited_fed_as_full": {"slope": round(219 / 255, 4)}, "expected_if_full_expanded_as_limited": {"slope": round(255 / 219, 4)},
       "arms": {}}  # fmt: skip
for arm, what in ARMS.items():
    p = f"{D}/{arm}/frames.yuv"
    if not os.path.exists(p):
        res["arms"][arm] = {"what": what, "state": "no frames.yuv"}
        continue
    fr = np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, H * 3 // 2, W)
    first = next((q for q in (f"{D}/{arm}/anchor-first.png", f"{D}/lxr-fl/anchor-first.png") if os.path.exists(q)))
    last = next((q for q in (f"{D}/{arm}/anchor-last.png", f"{D}/lxr-fl/anchor-last.png") if os.path.exists(q)))
    row = {"what": what, "frames": int(len(fr)), "pictures": [first, last],
           "Y_mean": {str(i): round(float(fr[i, :H].mean()), 2) for i in (0, 8, 24, 120, len(fr) - 1) if i < len(fr)},
           "frame0_against_first_picture": tone(fr[0, :H], tv_luma(first)),
           "last_frame_against_last_picture": tone(fr[len(fr) - 1, :H], tv_luma(last))}  # fmt: skip
    res["arms"][arm] = row
    print(arm, json.dumps(row), flush=True)
with open(OUT + ".tmp", "w") as f:
    json.dump(res, f, indent=1)
os.replace(OUT + ".tmp", OUT)
print("DONE")
