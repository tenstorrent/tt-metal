"""resize1321.py: which resize of the 1920x1088 start picture a clip's frame 0 matches, and the detail of frame 0
against that resize, on the whole frame and on the inside (a 16-pixel margin left out) (task 1321).
usage: resize1321.py SOURCE.jpg OURS.png CLIP.mp4 ...
'stretch' = the whole picture resized to 1344x768 (tt-metal main's prepare_keyframe_image for the first keyframe);
'cover' = serving's cover_crop (resize to 1356x768, 6 columns cut from each side); OURS.png = the picture our jobs used.
"""
import math
import subprocess
import sys

import numpy as np
from PIL import Image

W, H, M = 1344, 768, 16


def y0(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-map", "0:v:0", "-vsync", "passthrough",
                          "-vf", "extractplanes=y", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W).astype(np.float32)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def luma(im):
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    return 16 + (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) * 219 / 255


src = Image.open(sys.argv[1]).convert("RGB")
cands = {}
for name, f in (("lanczos", Image.LANCZOS), ("bicubic", Image.BICUBIC), ("bilinear", Image.BILINEAR)):
    cands["stretch-" + name] = src.resize((W, H), f)
s = max(W / src.width, H / src.height)
nw, nh = max(W, math.ceil(src.width * s)), max(H, math.ceil(src.height * s))
x, y = (nw - W) // 2, (nh - H) // 2
cands["cover-lanczos"] = src.resize((nw, nh), Image.LANCZOS).crop((x, y, x + W, y + H))
cands["ours-png"] = Image.open(sys.argv[2])
for k, im in cands.items():
    p = luma(im)
    print(f"picture {k:16s} lap whole {lap(p):6.1f} inside {lap(p[M:-M, M:-M]):6.1f}")
for clip in sys.argv[3:]:
    f = y0(clip)
    print(clip.split("/")[-1], "lap whole", round(lap(f), 1), "inside", round(lap(f[M:-M, M:-M]), 1))
    for k, im in cands.items():
        p = luma(im)
        mse = float(((f - p) ** 2).mean())
        print(f"   {k:16s} PCC {np.corrcoef(f.ravel(), p.ravel())[0, 1]:.4f} PSNR {10 * np.log10(255 ** 2 / mse):.2f} "
              f"D whole {lap(f) / lap(p):.3f} inside {lap(f[M:-M, M:-M]) / lap(p[M:-M, M:-M]):.3f} L {f.mean() - p.mean():+.2f}")
