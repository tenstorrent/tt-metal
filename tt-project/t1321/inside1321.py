"""inside1321.py: the chat's detail figure (Laplacian variance of the stored Y plane over the picture's) on the whole
frame and with a 16-pixel margin left out, at frames 0, 8, 24, 120 (task 1321).
usage: inside1321.py SOURCE.jpg OURS.png CLIP.mp4 ...
It also prints where the stretched whole picture (what tt-metal main conditions on) carries its extra edge energy.
"""
import subprocess
import sys

import numpy as np
from PIL import Image

W, H, M, FRAMES = 1344, 768, 16, (0, 8, 24, 120)


def ys(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-map", "0:v:0", "-vsync", "passthrough",
                          "-vf", "extractplanes=y", "-frames:v", str(FRAMES[-1] + 1), "-f", "rawvideo", "-pix_fmt", "gray",
                          "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def lapm(f):
    f = f.astype(np.float32)
    return -4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]


def luma(im):
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    return 16 + (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) * 219 / 255


src = Image.open(sys.argv[1]).convert("RGB")
ours = luma(Image.open(sys.argv[2]))
st = luma(src.resize((W, H), Image.LANCZOS))
for name, p in (("stretched whole picture", st), ("our cropped picture", ours)):
    e = lapm(p) ** 2
    print(f"{name}: mean squared Laplacian by column, left 10: {' '.join(f'{v:.0f}' for v in e.mean(axis=0)[:10])} | "
          f"right 10: {' '.join(f'{v:.0f}' for v in e.mean(axis=0)[-10:])} | all columns {e.mean():.0f} | "
          f"top 4 rows {e[:4].mean():.0f} bottom 4 rows {e[-4:].mean():.0f}")
ro, ri = lapm(ours).var(), lapm(ours[M:-M, M:-M]).var()
print("detail against our cropped picture: whole frame at frames 0 8 24 120 | 16-pixel margin left out")
for clip in sys.argv[3:]:
    y = ys(clip)
    whole = [lapm(y[k]).var() / ro for k in FRAMES]
    inside = [lapm(y[k][M:-M, M:-M]).var() / ri for k in FRAMES]
    print(f"{clip.split('/')[-1]:24s} {' '.join(f'{v:.2f}' for v in whole)} | {' '.join(f'{v:.2f}' for v in inside)}")
