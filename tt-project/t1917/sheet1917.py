#!/usr/bin/env python3
"""sheet1917.py (task 1917): the side-by-side sheet of one job: the device clip, the authors' fp32 run and, when
it is there, the authors' half-precision run, at the same frames. One row a frame, one column a clip. CPU only.
  sheet1917.py --dev frames-<arm>.npy --fp32 <PNG folder> [--half <PNG folder>] --out sheet.jpg
               [--frames 0,8,24,60,120,180,234,242] [--cell 672x384] [--crop x,y,w,h] [--title TEXT]
The device clip is its raw decode (I420, [T, H*3/2, W]); it is taken to RGB with the matrix whose luma fits the
fp32 run's frame 0 best (the pick of pix1917.py), studio range. --crop cuts the same window out of every clip at
full size instead of scaling the whole frame down. Prints one line a frame: luma PSNR of each clip against fp32."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--dev", required=True)
ap.add_argument("--fp32", required=True)
ap.add_argument("--half")
ap.add_argument("--out", required=True)
ap.add_argument("--frames", default="0,8,24,60,120,180,234,242")
ap.add_argument("--cell", default="672x384")
ap.add_argument("--crop")
ap.add_argument("--title", default="")
a = ap.parse_args()
KR = {"709": (0.2126, 0.7152, 0.0722), "601": (0.299, 0.587, 0.114)}
frames = [int(x) for x in a.frames.split(",")]
cw, ch = (int(x) for x in a.cell.split("x"))
crop = [int(x) for x in a.crop.split(",")] if a.crop else None


def png(d, i):
    return np.asarray(Image.open(Path(d) / ("%04d.png" % i)).convert("RGB"))


def luma(rgb, k):
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    return 16.0 + 219.0 * (k[0] * r + k[1] * g + k[2] * b) / 255.0


def psnr(x, y):
    m = np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255.0**2 / m)


dev = np.load(a.dev, mmap_mode="r")
h, w = dev.shape[1] * 2 // 3, dev.shape[2]
key = max(KR, key=lambda m: psnr(luma(png(a.fp32, 0), KR[m]), dev[0, :h]))
kr, kg, kb = KR[key]


def dev_rgb(i):
    f = np.asarray(dev[i])
    y = (f[:h].astype(np.float64) - 16.0) * 255.0 / 219.0
    u = f[h : h + h // 4].reshape(h // 2, w // 2).astype(np.float64) - 128.0
    v = f[h + h // 4 :].reshape(h // 2, w // 2).astype(np.float64) - 128.0
    u, v = (np.repeat(np.repeat(c, 2, 0), 2, 1) * 255.0 / 224.0 for c in (u, v))
    r = y + 2 * (1 - kr) * v
    b = y + 2 * (1 - kb) * u
    g = (y - kr * r - kb * b) / kg
    return np.clip(np.stack([r, g, b], -1) + 0.5, 0, 255).astype(np.uint8)


cols = [("device", dev_rgb), ("authors' code, fp32", lambda i: png(a.fp32, i))]
if a.half:
    cols.append(("authors' code, half precision", lambda i: png(a.half, i)))
pad, top, left = 6, 44, 64
W = left + len(cols) * (cw + pad)
H = top + len(frames) * (ch + pad)
sheet = Image.new("RGB", (W, H), (24, 24, 24))
d = ImageDraw.Draw(sheet)
d.text((8, 6), a.title + (" | window %s at full size" % a.crop if crop else ""), fill=(255, 255, 255))
for c, (name, _) in enumerate(cols):
    d.text((left + c * (cw + pad) + 4, 26), name, fill=(255, 255, 255))
for r, i in enumerate(frames):
    y0 = top + r * (ch + pad)
    d.text((6, y0 + ch // 2), "frame\n%d" % i, fill=(255, 255, 255))
    ref = luma(png(a.fp32, i), KR[key])
    line = ["frame %d" % i]
    for c, (name, get) in enumerate(cols):
        rgb = get(i)
        if c == 0:
            line.append("device %.2f dB" % psnr(np.asarray(dev[i, :h]), ref))
        elif c == 2:
            line.append("half precision %.2f dB" % psnr(luma(rgb, KR[key]), ref))
        im = Image.fromarray(rgb)
        if crop:
            x, y, w2, h2 = crop
            im = im.crop((x, y, x + w2, y + h2))
        sheet.paste(im.resize((cw, ch), Image.LANCZOS), (left + c * (cw + pad), y0))
    print(", ".join(line))
sheet.save(a.out, quality=90)
print("SHEET %s %dx%d, matrix BT.%s, columns: %s" % (a.out, W, H, key, "; ".join(n for n, _ in cols)))
