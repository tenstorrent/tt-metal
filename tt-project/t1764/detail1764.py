#!/usr/bin/env python3
"""task 1764: detail read fairly (order of message id 5314; the method's dated line is in tt-project/t1757/RULE.txt).
For each frame read and each window, the detail measures of task 1321 (tt-project/t1321/lx1321.py: hair band = mean
square of Y - gauss 0.8, edge band = mean square of gauss 0.8 - gauss 3.0, variance of the 4-neighbour Laplacian) as a
ratio to the same window of the start picture: raw, and matched, where the arm's window is first brought to the
picture window's luma mean and standard deviation. The measures have no DC term, so matched = raw / c^2 with
c = the window's standard deviation over the picture's (the contrast ratio, printed with them).
Frames are read from the lossless yuv420p files the driver keeps (Y plane, limited range); the picture's luma is
task 1321's pic_luma (BT.601, limited range).
Usage: detail1764.py --pic P --sub x,y,w,h --still x,y,w,h [--frames 8,24,120] <clip.yuv>...
Prints one JSON line a clip (DETAIL ...), then for each v1.3 clip with a v1.2 twin the table v1.2 against v1.3."""
import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

W, H, M16 = 1344, 768, 16
ap = argparse.ArgumentParser()
ap.add_argument("--pic", required=True)
ap.add_argument("--sub", required=True)
ap.add_argument("--still", required=True)
ap.add_argument("--frames", default="8,24,120")
ap.add_argument("yuv", nargs="+")
a = ap.parse_args()
FR = [int(x) for x in a.frames.split(",")]


def win(s):
    x, y, w, h = (int(v) for v in s.split(","))
    return (slice(y, y + h), slice(x, x + w))


WIN = {"subject": win(a.sub), "still": win(a.still), "frame": (slice(M16, H - M16), slice(M16, W - M16))}


def pic_luma(path):
    im = Image.open(path).convert("RGB")
    assert im.size == (W, H), im.size
    rgb = np.asarray(im, dtype=np.float32)
    return 16 + (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 219 / 255


def maps(y):
    b1 = gaussian_filter(y, 0.8, mode="reflect", truncate=4.0)
    b3 = gaussian_filter(y, 3.0, mode="reflect", truncate=4.0)
    lap = np.zeros_like(y)
    lap[1:-1, 1:-1] = -4 * y[1:-1, 1:-1] + y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]
    return (y - b1) ** 2, (b1 - b3) ** 2, lap


def figs(y):
    hair, edge, lap = maps(y)
    return {k: {"mean": float(y[w].mean()), "sd": float(y[w].std()), "hair": float(hair[w].mean()),
                "edge": float(edge[w].mean()), "lap": float(lap[w].var())} for k, w in WIN.items()}


def frame(path, i):
    n = os.path.getsize(path) // (W * H * 3 // 2)
    if i >= n:
        return None
    with open(path, "rb") as f:
        f.seek(i * (W * H * 3 // 2))
        return np.frombuffer(f.read(W * H), np.uint8).reshape(H, W).astype(np.float32)


ref = figs(pic_luma(a.pic))
rows = {}
for p in a.yuv:
    name = os.path.basename(p)[:-4]
    row = {"clip": name, "frames": os.path.getsize(p) // (W * H * 3 // 2), "f": {}}
    for i in FR:
        y = frame(p, i)
        if y is None:
            continue
        g = figs(y)
        row["f"][i] = {}
        for k in WIN:
            c = g[k]["sd"] / ref[k]["sd"]
            d = {"c": round(c, 3), "dL": round(g[k]["mean"] - ref[k]["mean"], 2)}
            for m in ("hair", "edge", "lap"):
                raw = g[k][m] / ref[k][m]
                d[m] = round(raw, 3)
                d[m + "_m"] = round(raw / c ** 2, 3)
            row["f"][i][k] = d
    rows[name] = row
    print("DETAIL " + json.dumps(row), flush=True)

# v1.2 against v1.3, per clip pair: the mean over the frames read of each ratio, and v1.2 over v1.3 less 1 in percent
print("TABLE clip window | contrast v1.3 v1.2 | measure: v1.3 raw, v1.2 raw, v1.2/v1.3 raw % | v1.3 matched, v1.2 matched, "
      "v1.2/v1.3 matched %   (mean of frames %s; ratios to the start picture's window)" % a.frames)
for name in sorted(rows):
    if "v13" not in name:
        continue
    twin = name.replace("v13", "v12")
    if twin not in rows:
        continue
    r3, r2 = rows[name]["f"], rows[twin]["f"]
    fs = [i for i in FR if i in r3 and i in r2]
    for k in WIN:
        def mean(r, m):
            return float(np.mean([r[i][k][m] for i in fs]))
        line = "TABLE %s %-7s | c %.3f %.3f |" % (name.split("-", 2)[-1], k, mean(r3, "c"), mean(r2, "c"))
        for m in ("hair", "edge", "lap"):
            x3, x2, m3, m2 = mean(r3, m), mean(r2, m), mean(r3, m + "_m"), mean(r2, m + "_m")
            line += " %s: %.2f %.2f %+.0f%% | %.2f %.2f %+.0f%% |" % (m, x3, x2, (x2 / x3 - 1) * 100, m3, m2,
                                                                      (m2 / m3 - 1) * 100)
        print(line)
        for i in fs:  # per frame, the Laplacian and hair rows, so a moved subject at frame 120 shows
            print("TABLEF %s %-7s f%-3d c %.3f %.3f | hair %.2f %.2f | hair_m %.2f %.2f | lap %.2f %.2f | lap_m %.2f %.2f"
                  % (name.split("-", 2)[-1], k, i, r3[i][k]["c"], r2[i][k]["c"], r3[i][k]["hair"], r2[i][k]["hair"],
                     r3[i][k]["hair_m"], r2[i][k]["hair_m"], r3[i][k]["lap"], r2[i][k]["lap"], r3[i][k]["lap_m"],
                     r2[i][k]["lap_m"]))
