#!/usr/bin/env python3
"""Task 1079: coarse frame-to-frame change of a clip, to read finenoise.py's tex_ratio beside the camera's own motion.
motion1079.py CLIP... -> one JSON line a clip. Gray, every frame, 1/8 size (area filter, so fine detail is averaged out);
coarse = mean |f[t+1] - f[t]| per frame pair in gray levels; median, mean and the share of pairs under 0.5. Decides nothing."""
import json
import subprocess
import sys

import numpy as np

W, H = 168, 96
for path in sys.argv[1:]:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo",
                          "-pix_fmt", "gray", "pipe:1"], capture_output=True).stdout
    f = np.frombuffer(raw[: len(raw) // (W * H) * W * H], np.uint8).reshape(-1, H, W).astype(np.float32)
    d = np.abs(f[1:] - f[:-1]).mean((1, 2))
    print(json.dumps({"clip": path.rsplit("/", 1)[-1], "frames": len(f), "coarse_median": round(float(np.median(d)), 3),
                      "coarse_mean": round(float(d.mean()), 3), "share_under_0.5": round(float((d < 0.5).mean()), 3),
                      "luma_mean": round(float(f.mean()), 1)}))
