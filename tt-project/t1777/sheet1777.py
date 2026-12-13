"""sheet1777.py <out.png> <start picture> <last picture> <label>=<clip.mp4> [<label>=<clip.mp4> ...]

FastH3 task 1777: one frame sheet of a seed. A row per clip, frames 8, 24, 120 and 235; per frame two crops at double
size: the hedgehog (202,342,256: head, face and spikes) and the sign text (1150,300,192, task 1712's sign window). The
top row holds the same crops of the start picture and of the last picture (cover-cropped to 1344x768).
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
WIN = (("hedgehog", 202, 342, 256), ("sign", 1150, 300, 192))
S = 2 * max(n for _, _, _, n in WIN)  # the row height: the largest window at double size
CW = sum(2 * n for _, _, _, n in WIN)  # the width of one frame's crops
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


def put(img, k, r, words):
    """The crops of one picture at double size, at frame column k of row r."""
    x0 = k * CW
    for wn, x, y, n in WIN:
        sheet.paste(img.crop((x, y, x + n, y + n)).resize((2 * n, 2 * n), Image.LANCZOS), (x0, r * (S + PAD) + PAD))
        d.text((x0 + 4, r * (S + PAD) + 4), f"{words}, {wn}", fill="white")
        x0 += 2 * n


rows = 1 + len(clips)
sheet = Image.new("RGB", (CW * len(IDX), rows * (S + PAD)), "black")
d = ImageDraw.Draw(sheet)
put(cover(Image.open(pic).convert("RGB")), 0, 0, "start picture")
put(cover(Image.open(last).convert("RGB")), 1, 0, "last picture")
for r, (label, clip) in enumerate(clips, start=1):
    for k, im in enumerate(frames_of(clip)):
        put(im, k, r, f"{label}, frame {IDX[k]}")
sheet.save(out)
print(out, sheet.size)
