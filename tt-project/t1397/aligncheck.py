#!/usr/bin/env python3
"""aligncheck.py (task 1397): does a full decode to rawvideo (joins.py, grid.py: ffmpeg's default frame sync) give the
same frames as a decode with -vsync 0 (strips.py)? Prints both frame counts, where the full decode repeats a frame
(whole-frame change exactly 0), where the two decodes first differ, and the sign-window change of two spans.
Read only. usage: aligncheck.py PATH [PATH ...]"""
import subprocess
import sys

import numpy as np


def dec(path, extra):
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                         "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip().split(",")
    W, H = int(pr[0]), int(pr[1])
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vf", "format=gray"] + extra +
                       ["-f", "rawvideo", "-"], capture_output=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W)


for path in sys.argv[1:]:
    a = dec(path, [])
    b = dec(path, ["-vsync", "0"])
    same = [t for t in range(len(a) - 1) if np.array_equal(a[t], a[t + 1])]
    sameb = [t for t in range(len(b) - 1) if np.array_equal(b[t], b[t + 1])]
    m = min(len(a), len(b))
    first = next((t for t in range(m) if not np.array_equal(a[t], b[t])), None)
    sh = next((s for s in (1, -1, 2) if all(np.array_equal(a[t + s], b[t]) for t in range(2, m - 3, 37))), None)
    print(f"ALIGN {path.split('/')[-1]} | full decode n={len(a)} | -vsync 0 n={len(b)} | full decode repeats frame at {same[:6]} "
          f"| -vsync 0 repeats at {sameb[:6]} | first frame that differs {first} | full[t+s]==vsync0[t] with s={sh}")
    sc = a.shape[2] / 1344.0
    x0, y0, s0 = int(round(1150 * sc)), int(round(300 * sc)), int(round(192 * sc))
    x0 = min(x0, a.shape[2] - s0)
    for nm, f in (("full", a), ("vsync0", b)):
        d = [float(np.abs(f[t + 1, y0:y0 + s0, x0:x0 + s0].astype(np.int16) - f[t, y0:y0 + s0, x0:x0 + s0]).mean())
             for t in range(len(f) - 1)]
        for lo, hi in ((0, 6), (63, 74), (148, 159)):
            if hi < len(d):
                print(f"  {nm:6s} sign-window change, file transitions {lo}..{hi - 1}: " + " ".join(f"{v:.2f}" for v in d[lo:hi]))
