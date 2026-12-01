#!/usr/bin/env python3
"""bgkept.py CLIP... -> one JSON line a clip: how much of the START FRAME's background is still in the picture later.
The top 45% of the frame (walls, signs, shelves: where the characters are not) of frame 0 is zoomed (1.0 to 2.2) and
shifted to fit the same band of a later frame; the score is the best normalised correlation found (1 = the same
background, moved by the camera; near 0 = a different background). Read at 25/50/75/100% of the clip.
  kept_50, kept_100   the score half way and at the end
  kept_min            the lowest of the four: a repainted background shows here"""
import json, subprocess, sys
import numpy as np
from PIL import Image

W, H = 448, 256
BAND = int(H * 0.45)


def frames(path):
    raw = subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                          "-pix_fmt", "gray", "pipe:1"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-6 else 0.0


def best(ref, cur):
    """ref, cur: full gray frames. Best NCC of the top band over zoom and shift of ref."""
    tb = cur[:BAND]
    out = -1.0
    im = Image.fromarray(ref.astype(np.uint8))
    for s in np.arange(1.0, 2.2001, 0.04):
        w2, h2 = int(round(W * s)), int(round(H * s))
        z = np.asarray(im.resize((w2, h2), Image.BILINEAR), np.float32)
        x0, y0 = (w2 - W) // 2, (h2 - H) // 2
        zb = z[y0:y0 + BAND, x0:x0 + W]
        # shift by phase correlation, then score on the overlap
        fa, fb = np.fft.rfft2(zb - zb.mean()), np.fft.rfft2(tb - tb.mean())
        x = fb * np.conj(fa)
        c = np.fft.irfft2(x / (np.abs(x) + 1e-6), s=zb.shape)
        k = int(c.argmax()); dy, dx = k // W, k % W
        dy = dy - BAND if dy > BAND // 2 else dy
        dx = dx - W if dx > W // 2 else dx
        if abs(dx) > W // 3 or abs(dy) > BAND // 3:
            dx = dy = 0
        ya, yb = max(0, dy), min(BAND, BAND + dy)
        xa, xb = max(0, dx), min(W, W + dx)
        a = zb[ya - dy:yb - dy, xa - dx:xb - dx]; b = tb[ya:yb, xa:xb]
        if a.size > 0.4 * zb.size:
            out = max(out, ncc(a, b))
    return out


for p in sys.argv[1:]:
    g = frames(p); n = len(g)
    v = [round(best(g[0], g[min(n - 1, int(n * f))]), 3) for f in (0.25, 0.5, 0.75, 0.999)]
    print(json.dumps({"clip": p.split("/")[-1], "frames": n, "kept_25": v[0], "kept_50": v[1], "kept_75": v[2],
                      "kept_100": v[3], "kept_min": min(v)}), flush=True)
