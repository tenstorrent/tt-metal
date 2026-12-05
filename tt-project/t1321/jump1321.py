"""jump1321.py: mean |frame k+1 - frame k| on the stored Y plane over the first frames of each clip (task 1321).
usage: jump1321.py CLIP.mp4 ...   (the stream's own frames: -map 0:v:0 -vsync passthrough)"""
import subprocess
import sys

import numpy as np

W, H, N = 1344, 768, 10
for clip in sys.argv[1:]:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-map", "0:v:0", "-vsync", "passthrough", "-frames:v", str(N),
                          "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True,
                         capture_output=True).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.int16)
    d = np.abs(y[1:] - y[:-1]).mean(axis=(1, 2))
    print(clip.rsplit("/", 1)[-1], " ".join(f"{v:.2f}" for v in d))
