#!/usr/bin/env python3
"""dbl1537.py OUT.jsonl NAME=CLIP...: double-picture index of task 1537 (CLIP = .mp4, or lossless .yuv yuv420p 1344x768).
Luma at 672x384, band-passed (Gaussian sigma 1 minus sigma 4), standardised: g_k. For t = 12, 24, .. 228 with the
anchors a = max(0, t-48) and b = min(242, t+48):
  blend  = share of g_t explained by the best mix of g_a and g_b taken in place (no shift);
  moved  = share of g_t explained by one anchor alone, moved by the best whole-frame shift (|dx|<=200, |dy|<=100 px
           at 672x384; circular cross-correlation), the larger of the two anchors;
  DI_t   = blend - moved: above 0 only when a cross-dissolve of two views explains the frame better than one moved view.
Beside it, the still copy of the start frame: Z_t = correlation of g_t with g_0 in place (largest within +-1 px),
given only when the best shift of g_t against g_0 is 8 px or more (the camera has left the start view), and cam_t,
that shift in px of the full-size frame. One JSON line a clip. Run with python -I."""
import json
import subprocess
import sys

import cv2
import numpy as np

W, H, N = 672, 384, 243


def frames(path):
    src = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1344x768", "-i", path] if path.endswith(".yuv") else ["-i", path]
    out = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", *src, "-map", "0:v:0", "-vf", f"scale={W}:{H}:flags=area,format=gray",
                          "-vsync", "0", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, check=True).stdout  # fmt: skip
    return np.frombuffer(out, np.uint8).reshape(-1, H, W)


def band(f):
    f = f.astype(np.float32)
    g = cv2.GaussianBlur(f, (0, 0), 1.0) - cv2.GaussianBlur(f, (0, 0), 4.0)
    g -= g.mean()
    return g / (g.std() + 1e-6)


def xcorr(gt, ga):  # correlation of gt with ga moved by (dy, dx), circular; [0, 0] is in place
    return np.fft.irfft2(np.fft.rfft2(gt) * np.conj(np.fft.rfft2(ga)), s=gt.shape) / gt.size


def peak(c, rx=200, ry=100):
    best = (-2.0, 0, 0)
    for ys, y0 in ((slice(0, ry + 1), 0), (slice(H - ry, H), -ry)):
        for xs, x0 in ((slice(0, rx + 1), 0), (slice(W - rx, W), -rx)):
            blk = c[ys, xs]
            i = int(blk.argmax())
            v = float(blk.flat[i])
            if v > best[0]:
                best = (v, y0 + i // blk.shape[1], x0 + i % blk.shape[1])
    return best


out = open(sys.argv[1], "a")
for item in sys.argv[2:]:
    name, clip = item.split("=", 1)
    fr = frames(clip)
    assert len(fr) == N, (clip, len(fr))
    g = {}
    rows = []
    for t in range(12, 229, 12):
        a, b = max(0, t - 48), min(N - 1, t + 48)
        for k in (0, t, a, b):
            if k not in g:
                g[k] = band(fr[k])
        ca, cb = xcorr(g[t], g[a]), xcorr(g[t], g[b])
        ra, rb, rab = float(ca[0, 0]), float(cb[0, 0]), float((g[a] * g[b]).mean())
        blend = (ra * ra + rb * rb - 2 * ra * rb * rab) / max(1 - rab * rab, 1e-3)
        moved = max(max(peak(ca)[0], 0.0), max(peak(cb)[0], 0.0)) ** 2
        c0 = xcorr(g[t], g[0])
        p0 = peak(c0)
        cam = 2 * float(np.hypot(p0[1], p0[2]))
        z = float(max(c0[dy, dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1))) if cam >= 8 else None
        rows.append({"t": t, "DI": round(blend - moved, 3), "blend": round(blend, 3), "moved": round(moved, 3), "rab": round(rab, 3),
                     "cam": round(cam, 1), "Z": None if z is None else round(z, 3)})  # fmt: skip
    di = [r["DI"] for r in rows]
    zs = [r["Z"] for r in rows if r["Z"] is not None]
    rec = {"name": name, "clip": clip, "DImax": max(di), "DImax_t": rows[int(np.argmax(di))]["t"], "DI_over": [r["t"] for r in rows if r["DI"] >= 0.1],
           "Zmax": max(zs) if zs else None, "cam_end": rows[-1]["cam"], "rows": rows}  # fmt: skip
    out.write(json.dumps(rec) + "\n")
    out.flush()
    print(name, "DImax", rec["DImax"], "at", rec["DImax_t"], "DI", di, "Zmax", rec["Zmax"], "cam", [r["cam"] for r in rows], flush=True)
