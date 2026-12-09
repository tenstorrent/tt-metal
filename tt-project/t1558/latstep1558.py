#!/usr/bin/env python3
"""latstep1558.py <final-latents.pt> <out.json>: the sideways shift between successive latent frames (task 1558).

Reads a saved latent of shape (1, C, T, H, W), and for each pair of latent frames t, t+1 takes the phase-correlation
shift of every channel (cv2.phaseCorrelate, Hanning window); the row is the median over the channels whose response
is in the upper half. One latent pixel is 16 picture pixels. Time layout (vae_minimax_h3.py): 17 picture frames per
5 latent frames; latent 5c is picture frame 17c alone, latent 5c+j (j = 1..4) holds picture frames 17c+4j-3 to 17c+4j.
A row is 'long' when its shift is over 1.15 times the median of its 6 neighbours on each side (a doubled step in one
of 4 picture frames makes the latent step 1.25 times); the 1.15 and the neighbours were fixed before the first run,
the frame layout in the last printed line was corrected after it. Read-only; a few seconds on one CPU.
"""
import json
import sys

import cv2
import numpy as np
import torch

x = torch.load(sys.argv[1], map_location="cpu", weights_only=True).float().numpy()[0]  # C, T, H, W
C, T, H, W = x.shape
win = cv2.createHanningWindow((W, H), cv2.CV_32F)
rows = []
for t in range(T - 1):
    got = []
    for c in range(C):
        a, b = np.ascontiguousarray(x[c, t]), np.ascontiguousarray(x[c, t + 1])
        (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
        got.append((dx, dy, resp))
    got.sort(key=lambda g: -g[2])
    top = got[: C // 2]
    rows.append([float(np.median([g[0] for g in top])), float(np.median([g[1] for g in top])), float(np.median([g[2] for g in top]))])
mag = np.array([abs(r[0]) for r in rows])
long = []
for t in range(T - 1):
    nb = np.concatenate([mag[max(0, t - 6) : t], mag[t + 1 : t + 7]])
    med = float(np.median(nb))
    if med > 0 and mag[t] / med > 1.15:
        long.append([t + 1, round(float(mag[t] / med), 2)])
out = {"shape": [C, T, H, W], "rows": rows, "median_dx": float(np.median(mag)), "long": long}
json.dump(out, open(sys.argv[2], "w"))
print("shape", out["shape"], "median latent shift %.3f latent px (%.1f picture px a latent frame)" % (out["median_dx"], 16 * out["median_dx"]))
print("shift into latent frame t, in picture px:", " ".join("%d:%.0f" % (t + 1, 16 * mag[t]) for t in range(T - 1)))
def frames(t):
    c, j = divmod(t, 5)
    return [17 * c, 17 * c] if j == 0 else [17 * c + 4 * j - 3, 17 * c + 4 * j]


out["long_picture_frames"] = [frames(f) for f, _ in long]
json.dump(out, open(sys.argv[2], "w"))
print("long (latent frame, ratio):", long, "| picture frames each holds (first, last):", out["long_picture_frames"])
