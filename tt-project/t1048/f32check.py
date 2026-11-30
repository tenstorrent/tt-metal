#!/usr/bin/env python3
"""f32check.py CLIP: how much of bandnoise.py's and finenoise.py's whole-frame figures is float32 rounding of their
summed-area tables (cumsum over the whole 1344x768 frame in float32), by redoing the same sums in float64."""
import subprocess, sys
import numpy as np
path = sys.argv[1]
w, h = 1344, 768
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-frames:v", "40", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], capture_output=True).stdout
g = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
def box(a, k):
    r = k // 2
    c = np.cumsum(np.cumsum(np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge"), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / float(k * k)
for k in (3, 5):
    out = {}
    for dt in (np.float32, np.float64):
        hp = [g[t].astype(dt) - box(g[t].astype(dt), k) for t in range(40)]
        d2 = [hp[t - 1] - 2 * hp[t] + hp[t + 1] for t in range(1, 39)]
        sig = np.sqrt(np.mean([float((d * d).mean()) for d in d2]) / 6)
        amp = np.sqrt(np.mean([float((x * x).mean()) for x in hp]))
        out[dt.__name__] = (sig, amp)
        if dt is np.float32: h32 = hp[0]
        else: err = float(np.sqrt(((hp[0] - h32) ** 2).mean())); rows = np.sqrt(((hp[0] - h32) ** 2).mean(1))
    print("box%d whole frame, 40 frames: float32 flicker %.3f amount %.3f | float64 flicker %.3f amount %.3f | rounding RMS %.3f gray levels (top rows %.3f, bottom rows %.3f)"
          % (k, *out["float32"], *out["float64"], err, rows[:64].mean(), rows[-64:].mean()))
