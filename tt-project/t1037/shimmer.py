#!/usr/bin/env python3
"""shimmer.py CLIP... -> one JSON line per clip: fine detail that boils from frame to frame.

Frames at full size, gray, every frame. Each 64x64 block is matched to the same block of the next frame by phase
correlation and shifted onto it in the Fourier domain (sub-pixel), so camera and object motion do not count. What is
left of the fine detail (2.5 to 16 px wavelengths) after that shift is temporal change of the detail itself.
  shimmer     textured blocks: leftover fine-detail energy as a share of the fine-detail energy there (median over
              blocks and frame pairs). 0 = detail moves rigidly, 1 = detail is new in every frame
  shimmer_p90 its 90th percentile over frame pairs (the worst stretches)
  noise_rms   all blocks: RMS of the leftover fine detail in gray levels (0-255), median; grain on flat areas shows here
  detail      median fine-detail RMS of the textured blocks, gray levels (how much detail there is to shimmer)
"""
import json, subprocess, sys
import numpy as np

B = 64
WIN = np.outer(np.hanning(B), np.hanning(B)).astype(np.float32)
FY, FX = np.meshgrid(np.fft.fftfreq(B), np.fft.fftfreq(B), indexing="ij")
R = np.hypot(FY, FX)
BAND = (R > 1 / 16) & (R < 0.4)
NORM = float(np.sqrt((WIN ** 2).sum()) * B)          # band RMS in gray levels = sqrt(sum |F|^2 over band) / NORM


def frames(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    w, h = (int(x) for x in p.stdout.strip().split(","))
    raw = subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray",
                          "pipe:1"], capture_output=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw[: n * w * h], np.uint8).reshape(n, h, w)


def blocks(f):
    h, w = f.shape
    f = f[: h // B * B, : w // B * B].astype(np.float32)
    return f.reshape(h // B, B, w // B, B).swapaxes(1, 2).reshape(-1, B, B)


def measure(path):
    g = frames(path)
    sh, ns, dt = [], [], []
    prev = np.fft.fft2(blocks(g[0]) * WIN)
    for i in range(1, len(g)):
        cur = np.fft.fft2(blocks(g[i]) * WIN)
        x = prev * np.conj(cur)
        c = np.fft.ifft2(x / (np.abs(x) + 1e-6)).real
        k = c.reshape(len(c), -1).argmax(1)
        py, px = k // B, k % B

        def sub(a, p, n):                               # parabola through the peak and its neighbours
            i0 = np.arange(len(c))
            l, m, r = a(i0, (p - 1) % n), a(i0, p), a(i0, (p + 1) % n)
            d = l - 2 * m + r
            return np.where(np.abs(d) > 1e-6, 0.5 * (l - r) / d, 0.0)
        dy = py + sub(lambda i0, q: c[i0, q, px], py, B)
        dx = px + sub(lambda i0, q: c[i0, py, q], px, B)
        dy = np.where(dy > B / 2, dy - B, dy)[:, None, None]
        dx = np.where(dx > B / 2, dx - B, dx)[:, None, None]
        e1, e2 = (np.abs(prev) ** 2 * BAND).sum((1, 2)), (np.abs(cur) ** 2 * BAND).sum((1, 2))
        res = None
        for sgn in (1, -1):                              # the sign convention: keep the shift that fits better
            ph = np.exp(sgn * 2j * np.pi * (FY * dy + FX * dx))
            r = (np.abs(cur - prev * ph) ** 2 * BAND).sum((1, 2))
            res = r if res is None else np.minimum(res, r)
        det = np.sqrt((e1 + e2) / 2) / NORM
        tex = det > 2.0                                   # blocks with fine detail above 2 gray levels RMS
        if tex.sum() >= 8:
            sh.append(float(np.median(res[tex] / (e1[tex] + e2[tex] + 1e-6))))
            dt.append(float(np.median(det[tex])))
        ns.append(float(np.median(np.sqrt(res) / NORM)))
        prev = cur
    return {"clip": path.split("/")[-1], "frames": len(g), "shimmer": round(float(np.median(sh)), 3) if sh else None,
            "shimmer_p90": round(float(np.percentile(sh, 90)), 3) if sh else None,
            "noise_rms": round(float(np.median(ns)), 2), "detail": round(float(np.median(dt)), 2) if dt else None}


for p in sys.argv[1:]:
    print(json.dumps(measure(p)), flush=True)
