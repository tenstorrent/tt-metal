#!/usr/bin/env python3
# firstpass1623.py <arm O label> <arm label>: first pass of the arm against arm O (dense, same noise) per seed: PSNR and PCC
# of the luma plane of the raw frames (frames/<clip>.yuv, I420 1344x768), whole clip and frames 0, 24, 120, 242; audio cosine.
import json, sys
import numpy as np
C = "/home/smarton/fasth3/data/t1623/clips"
o, a = sys.argv[1:3]
W, H = 1344, 768
FR = W * H * 3 // 2
def luma(arm, s):
    m = np.memmap(f"{C}/{arm}/frames/{arm}-ex4s-n243-f6-a-s{s}.yuv", dtype=np.uint8, mode="r")
    n = m.size // FR
    return m[: n * FR].reshape(n, FR)[:, : W * H]
def psnr(x, y):
    e = np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2)
    return float("inf") if e == 0 else float(10 * np.log10(255.0**2 / e))
def pcc(x, y):
    x = x.astype(np.float64).ravel() - x.mean(); y = y.astype(np.float64).ravel() - y.mean()
    return float((x @ y) / np.sqrt((x @ x) * (y @ y)))
rows = []
for s in (42, 43, 45):
    x, y = luma(o, s), luma(a, s)
    n = min(len(x), len(y))
    per = [psnr(x[i], y[i]) for i in range(n)]
    au = np.load(f"{C}/{o}/frames/{o}-ex4s-n243-f6-a-s{s}.audio.npy").astype(np.float64).ravel()
    av = np.load(f"{C}/{a}/frames/{a}-ex4s-n243-f6-a-s{s}.audio.npy").astype(np.float64).ravel()
    k = min(au.size, av.size)
    r = dict(seed=s, frames=n, psnr_mean_db=round(float(np.mean(per)), 2), psnr_min_db=round(float(np.min(per)), 2),
             psnr_at={i: round(per[i], 2) for i in (0, 24, 120, n - 1)}, pcc_at={i: round(pcc(x[i], y[i]), 4) for i in (0, 24, 120, n - 1)},
             audio_cosine=round(float(au[:k] @ av[:k] / np.sqrt((au[:k] @ au[:k]) * (av[:k] @ av[:k]))), 4))
    rows.append(r)
    print(json.dumps(r))
json.dump(rows, open(f"/home/smarton/fasth3/tt-metal/tt-project/t1623/firstpass-{a}.json", "w"), indent=1)
