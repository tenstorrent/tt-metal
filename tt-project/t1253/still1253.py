#!/usr/bin/env python
"""t1253: frame-to-frame change of a typical 32x32 block, second half of a pair's clips (added after stage 3's look).

  fasth3-cpu python -I still1253.py <tag> <W> <H> [<tag> <W> <H> ...]      (tag as under clips/, e.g. erosmax-5s-768x1344)

first.py's two flicker windows sit on the sign and the leaves at 1344x768 only; at other sizes they land on moving
content. This measure needs no window: per arm, the luma (0..255) of frames n/2..n-1; per 32x32 block and frame the
mean |Y[t]-Y[t-1]| (step) and the mean |Y[t]-(Y[t-1]+Y[t+1])/2| (shake: what a steady move does not make); per block
the median over time (a cut or a short move drops out), then the median and the lower quartile over the blocks (the
background, where the characters cover under half the frame). Prints one JSON line per pair; no verdict.
"""

import json
import sys

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1253")
from measure1253 import X, decode, luma  # noqa: E402


def arm(path, w, h):
    y = decode(path, "gray", w, h)
    n = len(y)
    y = luma(y[n // 2 :])
    bh, bw = h // 32, w // 32
    blk = lambda d: d[:, : bh * 32, : bw * 32].reshape(len(d), bh, 32, bw, 32).mean((2, 4))  # noqa: E731
    step = np.median(blk(np.abs(y[1:] - y[:-1])), 0)
    shake = np.median(blk(np.abs(y[1:-1] - 0.5 * (y[:-2] + y[2:]))), 0)
    q = lambda a: [round(float(np.percentile(a, p)), 3) for p in (25, 50)]  # noqa: E731
    return {"frames": n, "step_q25_med": q(step), "shake_q25_med": q(shake)}


a = sys.argv[1:]
for tag, w, h in zip(a[0::3], a[1::3], a[2::3]):
    r = {k: arm(X / "clips" / f"{tag}-{f}-s44.mp4", int(w), int(h)) for k, f in (("one", "one-pass-f6"), ("two", "two-pass-f8"))}
    r["two_over_one_shake_med"] = round(r["two"]["shake_q25_med"][1] / max(r["one"]["shake_q25_med"][1], 1e-6), 2)
    print(json.dumps({"tag": tag, **r}), flush=True)
