#!/usr/bin/env python3
"""task 1446: does a clip's still background move as a whole, or does it shimmer in place?
python -I bgshift1446.py OUT.json REF_FRAMES_DIR name=CLIP.yuv [name=CLIP.yuv ...]
From lossless frames only (the reference's png frames, a device clip's yuv), luma, 1344x768, in first.py's two still windows:
sign text (1150,300,192) and leaves (0,270,192), frames 24..last.
Per clip and window:
  track   shift in pixels (dx, dy) against frame 24 by phase correlation, at frames 48, 72, 96 and the last, and its largest size
  step    mean size of the frame-to-frame shift in pixels
  flicker more1420.py's static measure (mean |f[t+1]-f[t]| less its mean, grey levels) on the window's inner 160x160,
          as is and after the frame-to-frame shift is taken out of f[t+1] (what is left is not motion of the whole window)
A drift shows as a track that grows and a flicker that falls once the shift is out; shimmer keeps its flicker."""
import json
import subprocess
import sys

import numpy as np

W, H = 1344, 768
WINS = (("text", (1150, 300, 192)), ("leaves", (0, 270, 192)))


def shift_of(a, b):
    """(dy, dx, peak): b is a moved by (dy, dx) pixels; low-passed phase correlation with a log-parabola peak fit."""
    n = a.shape[0]
    h = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    A = np.fft.fft2((a - a.mean()) * h)
    B = np.fft.fft2((b - b.mean()) * h)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-6
    f = np.fft.fftfreq(n)
    R *= np.exp(-(f[:, None] ** 2 + f[None, :] ** 2) / (2 * 0.12 ** 2))
    r = np.fft.ifft2(R).real
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)

    def sub(vm, v0, vp):
        vm, v0, vp = (np.log(max(v, 1e-12)) for v in (vm, v0, vp))
        d = vm - 2 * v0 + vp
        return 0.0 if d == 0 else float(0.5 * (vm - vp) / d)

    dy = iy + sub(r[iy - 1, ix], r[iy, ix], r[(iy + 1) % n, ix])
    dx = ix + sub(r[iy, ix - 1], r[iy, ix], r[iy, (ix + 1) % n])
    dy = dy - n if dy > n / 2 else dy
    dx = dx - n if dx > n / 2 else dx
    return dy, dx, float(r[iy, ix])


def moved_back(b, dy, dx):
    """b with a shift of (dy, dx) pixels taken out (Fourier shift; the caller reads only the inner part)."""
    n = b.shape[0]
    f = np.fft.fftfreq(n)
    ph = np.exp(2j * np.pi * (f[:, None] * dy + f[None, :] * dx))
    return np.fft.ifft2(np.fft.fft2(b) * ph).real


def flick(d):
    return float(np.abs(d - d.mean()).mean())


out, ref_dir, pairs = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-framerate", "24", "-i", ref_dir + "/%04d.png", "-f", "rawvideo",
                      "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
fs = W * H * 3 // 2
clips = {"ref": np.frombuffer(raw, np.uint8).reshape(-1, fs)[:, :W * H].reshape(-1, H, W)}
for name, path in pairs:
    clips[name] = np.fromfile(path, np.uint8).reshape(-1, fs)[:, :W * H].reshape(-1, H, W)
res = {}
for name, y in clips.items():
    res[name] = {"frames": int(len(y))}
    for key, (x0, y0, S) in WINS:
        win = y[24:, y0:y0 + S, x0:x0 + S].astype(np.float64)
        m = 16
        track = [shift_of(win[0], w)[:2] for w in win]
        steps, as_is, left = [], [], []
        for t in range(len(win) - 1):
            dy, dx, _ = shift_of(win[t], win[t + 1])
            steps.append((dy * dy + dx * dx) ** 0.5)
            as_is.append(flick((win[t + 1] - win[t])[m:-m, m:-m]))
            left.append(flick((moved_back(win[t + 1], dy, dx) - win[t])[m:-m, m:-m]))
        size = [(dy * dy + dx * dx) ** 0.5 for dy, dx in track]
        at = {str(f): [round(track[f - 24][1], 2), round(track[f - 24][0], 2)] for f in (48, 72, 96, len(y) - 1) if f - 24 < len(track)}
        row = {"track_dx_dy": at, "track_max": round(max(size), 2), "track_max_at": int(np.argmax(size)) + 24,
               "step_mean": round(float(np.mean(steps)), 3), "step_max": round(float(np.max(steps)), 3),
               "flicker": round(float(np.mean(as_is)), 4), "flicker_shift_out": round(float(np.mean(left)), 4),
               "track_series": [[round(dx, 2), round(dy, 2)] for dy, dx in track]}
        res[name][key] = row
        print("BGSHIFT %-4s %-6s track dx,dy at %s; largest %.2f px at frame %d | step mean %.3f px, max %.3f | flicker %.4f, shift out %.4f (%.0f%% left)" % (
            name, key, " ".join("%s: %+.2f,%+.2f" % (f, v[0], v[1]) for f, v in at.items()), row["track_max"], row["track_max_at"],
            row["step_mean"], row["step_max"], row["flicker"], row["flicker_shift_out"], 100 * row["flicker_shift_out"] / max(row["flicker"], 1e-9)))
with open(out + ".tmp", "w") as f:
    json.dump(res, f)
import os
os.replace(out + ".tmp", out)
