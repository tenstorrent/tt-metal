#!/usr/bin/env python
"""t1253: is a clip's frame-to-frame change a move of the picture or a change of its texture? (added after stage 3's look)

  fasth3-cpu python -I move1253.py <tag> <W> <H> [<tag> <W> <H> ...]      (tag as under clips/, e.g. erosmax-6s-768x1344)

still1253.py reads a high step where the camera moves. Here each 32x32 block of frame t is matched against frame t-1
at every whole-pixel shift up to 5 px each way, and the smallest mean |difference| is kept (moved); the unshifted one
is raw. Frames n/2..n-1, every 4th pair; per block the median over time, then the median and lower quartile over the
blocks. A move leaves moved near a still clip's value; a texture that changes in place (shimmer) keeps it high.
Prints one JSON line per pair; no verdict.
"""

import json
import sys

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1253")
from measure1253 import X, decode, luma  # noqa: E402

M = 5


def arm(path, w, h):
    y = decode(path, "gray", w, h)
    n = len(y)
    y = luma(y[n // 2 :])
    bh, bw = (h - 2 * M) // 32, (w - 2 * M) // 32
    raws, moved = [], []
    for t in range(1, len(y), 4):
        a = y[t][M : M + bh * 32, M : M + bw * 32]
        best = None
        for dy in range(-M, M + 1):
            for dx in range(-M, M + 1):
                b = y[t - 1][M + dy : M + dy + bh * 32, M + dx : M + dx + bw * 32]
                e = np.abs(a - b).reshape(bh, 32, bw, 32).mean((1, 3))
                if dy == 0 and dx == 0:
                    raws.append(e)
                best = e if best is None else np.minimum(best, e)
        moved.append(best)
    q = lambda a: [round(float(np.percentile(np.median(np.stack(a), 0), p)), 3) for p in (25, 50)]  # noqa: E731
    return {"pairs": len(moved), "raw_q25_med": q(raws), "moved_q25_med": q(moved)}


a = sys.argv[1:]
for tag, w, h in zip(a[0::3], a[1::3], a[2::3]):
    r = {k: arm(X / "clips" / f"{tag}-{f}-s44.mp4", int(w), int(h)) for k, f in (("one", "one-pass-f6"), ("two", "two-pass-f8"))}
    r["two_over_one_moved_med"] = round(r["two"]["moved_q25_med"][1] / max(r["one"]["moved_q25_med"][1], 1e-6), 2)
    print(json.dumps({"tag": tag, **r}), flush=True)
