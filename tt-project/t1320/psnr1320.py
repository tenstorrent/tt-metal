#!/usr/bin/env python3
"""psnr1320.py: task #1320. PSNR and PCC of the stored Y plane between two clips (first pass of the verdict line).

  psnr1320.py OUT.json NAME=A,B ...     A, B: lossless .yuv (1344x768 yuv420p) or .mp4 (decoded to yuv420p)
Whole clip and frames 24 on; run through tt-project/harness/bin/fasth3-cpu with python -I -B.
"""
import json
import subprocess
import sys

import numpy as np

W, H = 1344, 768
FR = W * H * 3 // 2


def luma(path):
    if path.endswith(".yuv"):
        raw = np.fromfile(path, np.uint8)
    else:
        raw = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                                           capture_output=True, check=True).stdout, np.uint8)
    return raw.reshape(-1, FR)[:, :H * W]


def pair(a, b):
    a, b = luma(a), luma(b)
    n = min(len(a), len(b))
    out = {"frames": n}
    for key, t0 in (("all", 0), ("from24", 24)):
        se = sa = sb = saa = sbb = sab = 0.0
        worst = 0
        for t in range(t0, n):
            x, y = a[t].astype(np.float64), b[t].astype(np.float64)
            d = x - y
            se += float((d * d).sum())
            worst = max(worst, int(np.abs(d).max()))
            sa += float(x.sum()); sb += float(y.sum()); saa += float((x * x).sum()); sbb += float((y * y).sum()); sab += float((x * y).sum())
        m = (n - t0) * H * W
        mse = se / m
        cov = sab / m - sa / m * sb / m
        pcc = cov / ((saa / m - (sa / m) ** 2) ** 0.5 * (sbb / m - (sb / m) ** 2) ** 0.5)
        out[key] = {"mse": mse, "psnr": float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse), "pcc": pcc, "max_abs": worst}
    return out


if __name__ == "__main__":
    store = {}
    for arg in sys.argv[2:]:
        name, paths = arg.split("=", 1)
        a, b = paths.split(",")
        store[name] = {"a": a, "b": b, **pair(a, b)}
        r = store[name]
        print(f"{name:22s} PSNR {r['all']['psnr']:.2f} dB PCC {r['all']['pcc']:.6f} max |d| {r['all']['max_abs']}  "
              f"(frames 24 on: {r['from24']['psnr']:.2f} dB, {r['from24']['pcc']:.6f})", flush=True)
        json.dump(store, open(sys.argv[1], "w"), indent=1)
