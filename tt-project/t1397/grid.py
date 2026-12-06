#!/usr/bin/env python3
"""grid.py (task 1397): the measure of joins.py (task 1394, run 5023) on a fixed grid of windows, for the
'auto-still' window of RULE-ENCODE.txt (4). Read only; prints one JSON line.
Same arithmetic as joins.py: d[t] = mean |Y[t+1] - Y[t]| over a window for t >= 24, phase = (t - OFF) mod 17,
join ratio = mean d at phases 0..4 / median d, chunk-start ratio = mean d at phase 16 / median d.
Windows: joins.py's three (whole, sign 1150,300,192, leaves 0,270,192) and a grid of 192x192 windows at a
96-px step over 1344x768 (scaled with the width, as joins.py scales its windows): 13 x 7 = 91 windows.
std24 = standard deviation of the window's luma in the decode's frame 24 (file frame 24 + OFF).
usage: grid.py LABEL PATH [W H]   (W H for raw .yuv planar 4:2:0); env OFF as joins.py"""
import json
import os
import subprocess
import sys

import numpy as np

label, path = sys.argv[1:3]
if path.endswith(".yuv"):
    W, H = int(sys.argv[3]), int(sys.argv[4])
    raw = np.memmap(path, np.uint8, "r")
    fs = W * H * 3 // 2
    n = raw.size // fs
    Y = lambda t: np.asarray(raw[t * fs : t * fs + W * H]).reshape(H, W).astype(np.int16)
else:
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                         "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip().split(",")
    W, H = int(pr[0]), int(pr[1])
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vf", "format=gray", "-f", "rawvideo", "-"],
                       capture_output=True)
    a = np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W)
    n = a.shape[0]
    Y = lambda t: a[t].astype(np.int16)
OFF = int(os.environ.get("OFF", "0"))
T0 = 24
sc = W / 1344.0


def win(x, y, s):
    x0, y0, s0 = int(round(x * sc)), int(round(y * sc)), int(round(s * sc))
    x0 = min(x0, W - s0)
    return (slice(y0, y0 + s0), slice(x0, x0 + s0))


regs = {"whole": (slice(None), slice(None)), "sign": win(1150, 300, 192), "leaves": win(0, 270, 192)}
for gy in range(0, 768 - 192 + 1, 96):
    for gx in range(0, 1344 - 192 + 1, 96):
        regs[f"g{gx:04d}_{gy:03d}"] = win(gx, gy, 192)
d = {k: np.zeros(n - 1) for k in regs}
prev = Y(0)
for t in range(n - 1):
    cur = Y(t + 1)
    ad = np.abs(cur - prev)
    for k, sl in regs.items():
        d[k][t] = ad[sl].mean()
    prev = cur
f24 = Y(min(T0 + OFF, n - 1))
ts = np.arange(T0, n - 1)
ph = (ts - OFF) % 17
lat = np.isin(ph, (0, 4, 8, 12))
out = {"label": label, "path": path, "W": W, "H": H, "n": int(n), "off": OFF, "win": {}}
for k, sl in regs.items():
    v = d[k][T0:]
    med = float(np.median(v))
    e = {"med": round(med, 4), "std24": round(float(f24[sl].std()), 2)}
    if med > 0:
        e["join"] = round(float(v[ph <= 4].mean() / med), 4)
        e["step"] = round(float(v[ph == 16].mean() / med), 4)
        e["rest"] = round(float(v[ph > 4].mean() / med), 4)
        e["lat4"] = round(float(v[lat].mean() / med), 4)
        e["other"] = round(float(v[~lat].mean() / med), 4)
        e["step_gl"] = round(float(v[ph == 16].mean()), 4)
        e["plain_gl"] = round(float(v[(ph >= 9) & (ph <= 15) & (ph != 12)].mean()), 4)
    if k in ("whole", "sign", "leaves"):
        e["prof"] = [round(float(v[ph == p].mean() / med), 3) if med > 0 else None for p in range(17)]
    out["win"][k] = e
print("GRID " + json.dumps(out), flush=True)
