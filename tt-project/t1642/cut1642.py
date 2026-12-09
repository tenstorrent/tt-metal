#!/usr/bin/env python3
"""cut1642.py <clip.mp4>...: per clip, the frames where the whole picture changes at once (a cut), from the mean
absolute luma difference to the frame before at 336x192. Prints the 3 largest steps, the median step and, for the
static windows of qual1573 (sign text, leaves), nothing: reading only. Task 1642, line 10 (what the seed 44 flicker
rows measure)."""
import subprocess, sys
import numpy as np

W, H = 336, 192
for clip in sys.argv[1:]:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", f"scale={W}:{H},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
    d = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2))
    top = np.argsort(d)[::-1][:3]
    name = clip.rsplit("/", 1)[-1]
    print(f"{name}: frames {len(f)}, median step {np.median(d):.2f}, largest steps "
          + ", ".join(f"frame {int(i) + 1}: {d[i]:.1f}" for i in top)
          + f"; mean luma at 0/120/240/last {f[0].mean():.1f}/{f[120].mean():.1f}/{f[240].mean():.1f}/{f[-1].mean():.1f}")
