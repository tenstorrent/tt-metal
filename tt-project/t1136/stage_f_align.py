#!/usr/bin/env python3
"""Stage (f) helper of task 1136: which clip frame each frame of the captured canvas is.

stage_f.py compared canvas frame k with clip frame k. Here each canvas frame's CPU luma (BT.601 limited range) is set
against clip frames 0..N on every 4th pixel, and the clip frame with the smallest mean absolute difference is named.
    python3 -I -B stage_f_align.py <clips dir> <clip name> [N]
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("stage_f", os.path.join(HERE, "stage_f.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def main():
    root, name = sys.argv[1], sys.argv[2]
    last = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    cv, how = S.canvas(root, name)
    if cv is None:
        print("no canvas (%s)" % how)
        return 1
    rec = json.load(open(os.path.join(root, name + ".json")))
    w, h = 1344, 768
    n = int(rec["raw"]["shape"][0])
    raw = np.memmap(os.path.join(root, name + ".yuv"), dtype=np.uint8, mode="r").reshape(n, h * 3 // 2, w)
    clip = raw[: last + 1, :h:4, ::4].astype(np.float64)
    print("canvas %s, clip frames 0..%d of %d, every 4th pixel" % (list(cv.shape), last, n))
    for k in range(cv.shape[1]):
        y = S.bt601(cv[:, k, ::4, ::4])[0]
        d = np.abs(clip - y[None]).mean((1, 2))
        best = int(d.argmin())
        e = clip[best] - y
        print("canvas frame %2d: nearest clip frame %3d (mean abs %.3f, mean %+.3f); clip frame %2d gives %.3f"
              % (k, best, d[best], e.mean(), k, d[k] if k <= last else float("nan")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
