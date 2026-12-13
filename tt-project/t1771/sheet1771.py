"""sheet1771.py <out.png> <start picture> <last picture> <label>=<clip.mp4> [<label>=<clip.mp4> ...]

FastH3 task 1771: one frame sheet of a seed. A row per clip, frames 8, 24, 120 and 235; per frame two crops at double
size: the hedgehog's fur (576,330,192) and the sign text (1150,300,192), task 1712's windows (stillsA1712.py). The top
row holds the same crops of the start picture and of the last picture (cover-cropped to 1344x768).
"""
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

out, pic, last = sys.argv[1:4]
clips = [a.split("=", 1) for a in sys.argv[4:]]
W, H = 1344, 768
IDX = [8, 24, 120, 235]
WIN = (("fur", 576, 330, 192), ("sign", 1150, 300, 192))
S = 384  # a 192 px window at double size
PAD = 22


def cover(img):
    k = max(W / img.width, H / img.height)
    nw, nh = max(W, math.ceil(img.width * k)), max(H, math.ceil(img.height * k))
    x, y = (nw - W) // 2, (nh - H) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + W, y + H))


def frames_of(clip):
    sel = "+".join("eq(n\\,%d)" % i for i in IDX)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", f"select='{sel}'", "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True).stdout  # fmt: skip
    fs = W * H * 3
    got = [Image.fromarray(np.frombuffer(raw[k * fs:(k + 1) * fs], np.uint8).reshape(H, W, 3)) for k in range(len(raw) // fs)]
    if len(got) != len(IDX):
        sys.exit(f"{clip}: {len(got)} of {len(IDX)} frames")
    return got


def crop2(img, x, y, n):
    return img.crop((x, y, x + n, y + n)).resize((S, S), Image.LANCZOS)


rows = 1 + len(clips)
sheet = Image.new("RGB", (S * len(IDX) * len(WIN), rows * (S + PAD)), "black")
d = ImageDraw.Draw(sheet)
col = 0
for name, im in (("start picture", cover(Image.open(pic).convert("RGB"))), ("last picture", cover(Image.open(last).convert("RGB")))):
    for wn, x, y, n in WIN:
        sheet.paste(crop2(im, x, y, n), (col * S, PAD))
        d.text((col * S + 4, 4), f"{name}, {wn}", fill="white")
        col += 1
for r, (label, clip) in enumerate(clips, start=1):
    for k, im in enumerate(frames_of(clip)):
        for j, (wn, x, y, n) in enumerate(WIN):
            c = k * len(WIN) + j
            sheet.paste(crop2(im, x, y, n), (c * S, r * (S + PAD) + PAD))
            d.text((c * S + 4, r * (S + PAD) + 4), f"{label}, frame {IDX[k]}, {wn}", fill="white")
sheet.save(out)
print(out, sheet.size)
