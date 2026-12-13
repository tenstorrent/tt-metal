#!/usr/bin/env python3
"""Task 1736, item 3 of the 00:22 PST order (message id 5154): is the all-6 arm's lower VBench imaging the picture
or the faster camera?  alike1736.py [--cut]

Per scoring clip (text, seeds 42-44, stock and the all-6 arm) the camera speed of each frame, px a frame at full
size: the shift from the frame before by phase correlation on the grey frames at half size (Hann window, sub-pixel
by a parabola fit), then a mean over 5 frames. Per seed the frames kept are those where the two clips' speeds
differ by at most TOL (10 %) of their mean. --cut writes, for both clips of a seed, the kept frames (same frame
numbers in both) and, as the control, all frames, each libx264 crf 4, for VBench imaging_quality (fasth3-score)."""
import os, subprocess, sys
import numpy as np

D = "/home/smarton/fasth3/data/flash-sol/post"
SRC = D + "/fl1736-sol6-vs-fl1736-stock/clips/fl1736-{arm}-mos-n243-fx-t-s{seed}-raw.mp4"
OUT = D + "/alike"
TOL = float(os.environ.get("ALIKE_TOL", "0.10"))
W, H = 672, 384


def grey(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H},format=gray", "-vsync", "0",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).astype(np.float32).reshape(-1, H, W)


def speed(fs):
    win = np.outer(np.hanning(H), np.hanning(W)).astype(np.float32)
    ft = [np.fft.rfft2((f - f.mean()) * win) for f in fs]
    v = [0.0]
    for a, b in zip(ft, ft[1:]):
        r = a * np.conj(b)
        c = np.fft.irfft2(r / (np.abs(r) + 1e-6), s=(H, W))
        y, x = np.unravel_index(int(c.argmax()), c.shape)

        def sub(m1, m0, p1):
            d = m1 - 2 * m0 + p1
            return 0.0 if d == 0 else 0.5 * (m1 - p1) / d

        dy = y + sub(c[y - 1, x], c[y, x], c[(y + 1) % H, x])
        dx = x + sub(c[y, x - 1], c[y, x], c[y, (x + 1) % W])
        dy, dx = (dy - H if dy > H / 2 else dy), (dx - W if dx > W / 2 else dx)
        v.append(2.0 * float(np.hypot(dx, dy)))
    v = np.array(v)
    v[0] = v[1]
    return np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, mode="valid")


def runs(keep):
    out, a = [], None
    for i, k in enumerate(list(keep) + [False]):
        if k and a is None:
            a = i
        if not k and a is not None:
            out.append((a, i - 1))
            a = None
    return out


def cut(src, dst, rr):
    sel = "+".join(f"between(n\\,{a}\\,{b})" for a, b in rr)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", f"select='{sel}',setpts=N/FRAME_RATE/TB", "-an",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "4", "-pix_fmt", "yuv420p", dst], check=True)


os.makedirs(OUT, exist_ok=True)
print(f"camera speed px a frame (phase correlation, 5-frame mean); kept = frames where the two speeds differ by at most {TOL:.0%} of their mean")
for seed in (42, 43, 44):
    pa, ps = SRC.format(arm="sol6", seed=seed), SRC.format(arm="stock", seed=seed)
    va, vs = speed(grey(pa)), speed(grey(ps))
    n = min(len(va), len(vs))
    va, vs = va[:n], vs[:n]
    keep = np.abs(va - vs) <= TOL * (va + vs) / 2
    rr = runs(keep)
    k = int(keep.sum())
    msg = f"seed {seed}: all {n} frames: all-6 {va.mean():.2f}, stock {vs.mean():.2f} px a frame; kept {k} frames"
    if k:
        msg += f" (all-6 {va[keep].mean():.2f}, stock {vs[keep].mean():.2f} px a frame) in {len(rr)} runs: " + " ".join(f"{a}-{b}" for a, b in rr)
    print(msg)
    if "--cut" in sys.argv and k >= 16:
        for arm, p in (("sol6", pa), ("stock", ps)):
            cut(p, f"{OUT}/fl1736-{arm}-mos-s{seed}-alike.mp4", rr)
            cut(p, f"{OUT}/fl1736-{arm}-mos-s{seed}-allfr.mp4", [(0, n - 1)])
        print(f"seed {seed}: cut to {OUT}")
