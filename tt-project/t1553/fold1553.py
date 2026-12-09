#!/usr/bin/env python3
"""A once-a-second longer step, read without needing a steady pan.

fold1553.py <out.json> <label>=<clip> ...

Per clip: d[t] = mean |Y[t] - Y[t-1]| on frames scaled to 336 px wide, r[t] = d[t] over the median of
its 12 neighbours each side.  The r series is folded by 24 frames: for each phase p the median of r over
the frames t = p mod 24.  A frame dropped once a second shows as one phase whose median r stands well
above 1 while the others stay near 1.  Prints the top phase, its median r, how many of its frames have
r > 1.25, and the next phase for contrast.
"""
import json
import subprocess
import sys

import numpy as np

W, H = 336, 192


def frames(path):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)


def fold(path):
    y = frames(path)
    d = np.abs(y[1:] - y[:-1]).mean(axis=(1, 2))  # d[i] is the step into frame i + 1
    n = len(d)
    r = np.ones(n)
    for i in range(n):
        lo, hi = max(0, i - 12), min(n, i + 13)
        nb = np.concatenate([d[lo:i], d[i + 1 : hi]])
        m = np.median(nb)
        r[i] = d[i] / m if m > 1e-6 else 1.0
    t = np.arange(1, n + 1)  # frame index of each step
    ph = []
    for p in range(24):
        v = r[(t % 24 == p) & (t >= 12)]
        ph.append((float(np.median(v)), int((v > 1.25).sum()), len(v), p))
    ph.sort(reverse=True)
    top, nxt = ph[0], ph[1]
    return {
        "frames": int(len(y)),
        "mean_diff": round(float(d.mean()), 3),
        "top_phase": top[3],
        "top_median_r": round(top[0], 3),
        "top_over": f"{top[1]}/{top[2]}",
        "top_frames": [int(x) for x in t[(t % 24 == top[3]) & (r > 1.25)]],
        "next_phase": nxt[3],
        "next_median_r": round(nxt[0], 3),
        "r": [round(float(x), 3) for x in r],
    }


def main():
    out, rows = sys.argv[1], {}
    for a in sys.argv[2:]:
        label, path = a.split("=", 1)
        row = fold(path)
        rows[label] = dict(row, path=path)
        print(label, {k: v for k, v in row.items() if k != "r"}, flush=True)
        json.dump(rows, open(out, "w"))


if __name__ == "__main__":
    main()
