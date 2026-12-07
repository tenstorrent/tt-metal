#!/usr/bin/env python3
"""look1418.py OUT.png FRAME TAG=PATH.yuv ...: one column a clip (1344x768 yuv420p): the frame at half size, the
difference to the previous frame x8 at half size, and the 2x crop of the fur box (100,330,320,240)."""
import sys
import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
FS = W * H * 3 // 2
BOX = (100, 330, 320, 240)


def rgb(path, i):
    with open(path, "rb") as f:
        f.seek(FS * i)
        b = np.frombuffer(f.read(FS), np.uint8)
    y = b[:W * H].reshape(H, W).astype(np.float32)
    u = b[W * H:W * H * 5 // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    v = b[W * H * 5 // 4:].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    y = (y - 16) * 255 / 219
    r, g, bl = y + 1.5748 * v * 255 / 224, y - (0.1873 * u + 0.4681 * v) * 255 / 224, y + 1.8556 * u * 255 / 224
    return np.clip(np.stack([r, g, bl], -1), 0, 255)


out, fr = sys.argv[1], int(sys.argv[2])
cols = []
for a in sys.argv[3:]:
    tag, path = a.split("=", 1)
    a1, a0 = rgb(path, fr), rgb(path, fr - 1)
    d = np.clip(np.abs(a1 - a0) * 8, 0, 255)
    x, y, w, h = BOX
    crop = Image.fromarray(a1[y:y + h, x:x + w].astype(np.uint8)).resize((w * 2, h * 2), Image.LANCZOS)
    half = lambda im: Image.fromarray(im.astype(np.uint8)).resize((W // 2, H // 2), Image.LANCZOS)
    col = Image.new("RGB", (W // 2, H + h * 2 + 20))
    col.paste(half(a1), (0, 20)); col.paste(half(d), (0, 20 + H // 2)); col.paste(crop, (0, 20 + H))
    ImageDraw.Draw(col).text((4, 4), f"{tag} frame {fr}: colour, |f - f-1| x8, fur box 2x", fill=(255, 255, 0))
    cols.append(col)
sheet = Image.new("RGB", (sum(c.width for c in cols), max(c.height for c in cols)))
x = 0
for c in cols:
    sheet.paste(c, (x, 0)); x += c.width
sheet.save(out)
print(out)
