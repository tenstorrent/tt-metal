"""Task 2082, low-files read: per region (rail, reel) of a yuv420p clip, how still and how sharp it is, and a context
picture with the region's box drawn. Use: low2082.py <clip.yuv> <tag> <out dir> [--size 1344x768]"""
import argparse, json
import numpy as np
from PIL import Image, ImageDraw

REG = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}
ap = argparse.ArgumentParser()
ap.add_argument("yuv"); ap.add_argument("tag"); ap.add_argument("out"); ap.add_argument("--size", default="1344x768")
a = ap.parse_args()
w, h = map(int, a.size.split("x"))
fs = w * h * 3 // 2
mm = np.memmap(a.yuv, dtype=np.uint8, mode="r")
n = mm.size // fs
y = np.stack([np.asarray(mm[i * fs : i * fs + w * h]).reshape(h, w) for i in range(n)])
row = {"tag": a.tag, "frames": n}
for name, (x0, x1, y0, y1) in REG.items():
    r = y[:, y0:y1, x0:x1].astype(np.float32)
    med = np.median(r, axis=0)
    gy, gx = np.gradient(med)
    g = np.hypot(gx, gy)
    d1 = np.abs(r[1:] - r[:-1]).mean(axis=(1, 2))  # frame t against t-1, index t-1
    d2 = np.abs(r[:-2] - 2 * r[1:-1] + r[2:]).mean(axis=(1, 2))  # frame t = index + 1
    t = np.arange(1, n - 1)
    k17 = (t % 17 == 0)
    step = np.abs(r[17::17][: (n - 1) // 17] - r[16::17][: (n - 1) // 17]).mean()  # frame 17k against 17k-1
    row[name] = {
        "mean_luma": round(float(r.mean()), 1),
        "median_luma_std": round(float(med.std()), 2),  # contrast of the still picture in the region
        "edge_top15": round(float(g[g >= np.quantile(g, 0.85)].mean()), 2),  # edge strength of the median
        "frame_diff_mean": round(float(d1.mean()), 3),
        "frame_diff_median": round(float(np.median(d1)), 3),
        "drift_first_last": round(float(np.abs(r[1] - r[-2]).mean()), 2),  # how far the region moved over the clip
        "dev_from_median": round(float(np.abs(r - med).mean()), 2),
        "d2_at_17k": round(float(d2[k17].mean()), 3),
        "d2_elsewhere": round(float(d2[~k17].mean()), 3),
        "diff_17k_vs_before": round(float(step), 3),
    }
    # context: region +- 110 px at frames 16 and 120, 2x, with the box
    X0, X1, Y0, Y1 = max(0, x0 - 110), min(w, x1 + 110), max(0, y0 - 110), min(h, y1 + 110)
    tiles = []
    for f in (16, min(120, n - 1), n - 2):
        im = Image.fromarray(y[f, Y0:Y1, X0:X1]).resize(((X1 - X0) * 2, (Y1 - Y0) * 2), Image.LANCZOS).convert("RGB")
        ImageDraw.Draw(im).rectangle([(x0 - X0) * 2, (y0 - Y0) * 2, (x1 - X0) * 2, (y1 - Y0) * 2], outline=(255, 40, 40), width=2)
        tiles.append(im)
    W = sum(i.width for i in tiles) + 8 * (len(tiles) - 1)
    sheet = Image.new("RGB", (W, tiles[0].height), (0, 0, 0))
    x = 0
    for i in tiles:
        sheet.paste(i, (x, 0)); x += i.width + 8
    sheet.save(f"{a.out}/{a.tag}-ctx-{name}.png")
print("LOW " + json.dumps(row))
