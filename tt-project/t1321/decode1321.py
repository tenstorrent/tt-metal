import subprocess, sys
import numpy as np
def y(path, extra):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-map", "0:v:0", *extra, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 768, 1344)
for clip in sys.argv[1:]:
    a = y(clip, []); b = y(clip, ["-vsync", "passthrough"])
    d = lambda v, i, j: round(float(np.abs(v[i].astype(np.float32) - v[j]).mean()), 3)
    print(clip.split("/")[-1], "default frames", len(a), "f1-f0", d(a, 1, 0), "f2-f1", d(a, 2, 1), "last-prev", d(a, -1, -2),
          "| passthrough frames", len(b), "f1-f0", d(b, 1, 0), "f2-f1", d(b, 2, 1),
          "| default[k+1]==passthrough[k] for k=1..5:", [bool((a[k + 1] == b[k]).all()) for k in range(1, 6)] if len(a) > 6 else None)
