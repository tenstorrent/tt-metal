"""Crops for the look (task 2075): for each region, the frames of two windows side by side (luma, nearest-neighbour
upscale) and under each its absolute difference to the frame before, amplified.
Use: crops2075.py <clip.yuv> <tag> <out dir> [--size 1344x768] [--wins 15-19,32-36] [--gain 16]"""
import argparse
import numpy as np
from PIL import Image, ImageDraw

REG = {"rail": (1190, 1326, 219, 261, 2), "reel": (620, 681, 428, 462, 4)}  # x0, x1, y0, y1, upscale
M = 12
ap = argparse.ArgumentParser()
ap.add_argument("yuv")
ap.add_argument("tag")
ap.add_argument("out")
ap.add_argument("--size", default="1344x768")
ap.add_argument("--wins", default="15-19,32-36")
ap.add_argument("--gain", type=float, default=16)
a = ap.parse_args()
w, h = map(int, a.size.split("x"))
fs = w * h * 3 // 2
mm = np.memmap(a.yuv, dtype=np.uint8, mode="r")
luma = lambda t: np.asarray(mm[t * fs : t * fs + w * h]).reshape(h, w).astype(np.float32)
wins = [tuple(int(v) for v in s.split("-")) for s in a.wins.split(",")]
for name, (x0, x1, y0, y1, up) in REG.items():
    X0, X1, Y0, Y1 = x0 - M, x1 + M, y0 - M, y1 + M
    cw, ch = (X1 - X0) * up, (Y1 - Y0) * up
    n = max(b - a_ + 1 for a_, b in wins)
    img = Image.new("L", (n * (cw + 4), len(wins) * 2 * (ch + 14)), 40)
    dr = ImageDraw.Draw(img)
    for wi, (f0, f1) in enumerate(wins):
        for i, t in enumerate(range(f0, f1 + 1)):
            c = luma(t)[Y0:Y1, X0:X1]
            d = np.abs(c - luma(t - 1)[Y0:Y1, X0:X1]) * a.gain
            for row, arr in enumerate((c, d)):
                im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((cw, ch), Image.NEAREST)
                x, y = i * (cw + 4), (wi * 2 + row) * (ch + 14)
                img.paste(im, (x, y + 12))
                dr.text((x + 2, y), f"{a.tag} f{t}" + ("" if row == 0 else f" |f{t}-f{t-1}| x{a.gain:g}"), fill=255)
    img.save(f"{a.out}/{a.tag}-{name}.png")
    print(f"{a.out}/{a.tag}-{name}.png", img.size)
