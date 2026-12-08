#!/usr/bin/env python3
"""sheet1460.py OUT_DIR: the look of the chained test (RULE-headturn.txt 'CHAINED TEST', task 1460), from the lossless frames.
join<n>.png (n = 1, 2, 3): 3x crops (nearest pixel, fixed boxes, no tracking: a jump at the join shows as a jump) of the
eye, the cheek and the right mouth corner; one row an arm (S, R, F); columns frame 242 of clip n, frames 0 and 2 of clip n+1.
steps.png: the frame steps at each join as pictures, |luma difference| x 8 of the whole frame at 300 x 171;
rows arm x join, columns 241 to 242 (the step before the join), 242 to 0, 0 to 1, 1 to 2.
Arms as joins1460.py: T1460_ARMSPEC="ARM=PREFIX:TOKEN,..." in display order (default "S=srv:f4-eu,R=srv:f3-eu,F=srv:f3r1-2e"),
frames from /home/smarton/fasth3/data/t1460/out/<PREFIX>/<PREFIX>-fafl-10-<TOKEN>-s44-c<k>.yuv (T1460_SRC: one folder for all).
Run with python -I."""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

W, H, Z = 1344, 768, 3
SRC = os.environ.get("T1460_SRC")  # one folder for all arms (a dry run); unset: out/<PREFIX> of each arm
SPEC = [s.split("=", 1) for s in os.environ.get("T1460_ARMSPEC", "S=srv:f4-eu,R=srv:f3-eu,F=srv:f3r1-2e").split(",")]
ARMS = tuple(a for a, _ in SPEC)
PFX = {a: v.split(":", 1)[0] for a, v in SPEC}
TOK = {a: v.split(":", 1)[1] for a, v in SPEC}
DESC = {"f4-eu": "one pass of 4", "f3-eu": "one pass of 3", "f3r1-2e": "3 small + 1 refine"}
BOX = {"eye": (690, 288, 104, 72), "cheek": (790, 440, 104, 72), "mouth": (650, 625, 104, 90)}
odir = sys.argv[1]
os.makedirs(odir, exist_ok=True)
clips = {(a, k): np.memmap(f"{SRC or '/home/smarton/fasth3/data/t1460/out/' + PFX[a]}/{PFX[a]}-fafl-10-{TOK[a]}-s44-c{k}.yuv",
                           np.uint8, "r").reshape(-1, H * 3 // 2, W)
         for a in ARMS for k in (1, 2, 3, 4)}
loads = list(dict.fromkeys(PFX[a] for a in ARMS))
LOADS = "v1t" if loads == ["srv"] else "; ".join(
    " and ".join(a for a in ARMS if PFX[a] == x) + (" srv: v1t" if x == "srv" else f" load {x}") for x in loads)


def rgb(a, k, f):
    return cv2.cvtColor(np.ascontiguousarray(clips[(a, k)][f]), cv2.COLOR_YUV2RGB_I420)


def crop(img, box):
    x, y, w, h = box
    return cv2.resize(img[y:y + h, x:x + w], (w * Z, h * Z), interpolation=cv2.INTER_NEAREST)


def block(n, key):
    """One region of join n: a header line, then one row an arm with three crops each."""
    x, y, w, h = BOX[key]
    cols = [(n, 242), (n + 1, 0), (n + 1, 2)]
    im = Image.new("RGB", (40 + 3 * w * Z, 18 + len(ARMS) * (h * Z + 2)), "white")
    d = ImageDraw.Draw(im)
    d.text((4, 3), f"{key} ({x},{y},{w},{h}) 3x    " + "    |    ".join(f"clip {k} frame {f}" for k, f in cols), fill="black")
    for r, a in enumerate(ARMS):
        d.text((12, 18 + r * (h * Z + 2) + h * Z // 2), a, fill="black")
        for c, (k, f) in enumerate(cols):
            im.paste(Image.fromarray(crop(rgb(a, k, f), BOX[key])), (40 + c * w * Z, 18 + r * (h * Z + 2)))
    return im


for n in (1, 2, 3):
    e, c, m = block(n, "eye"), block(n, "cheek"), block(n, "mouth")
    sheet = Image.new("RGB", (e.width + m.width + 8, max(e.height + c.height + 26, m.height + 20)), "white")
    ImageDraw.Draw(sheet).text((4, 4), f"join {n}: " + ", ".join(f"{a} = {DESC.get(TOK[a], TOK[a])}" for a in ARMS)
                               + f" ({LOADS}, face scene, seed 44; lossless frames)", fill="black")
    sheet.paste(e, (0, 20))
    sheet.paste(c, (0, 26 + e.height))
    sheet.paste(m, (e.width + 8, 20))
    sheet.save(f"{odir}/join{n}.png")

CW, CH = 300, 171
steps = [("241-242", 0), ("242-0", 1), ("0-1", 2), ("1-2", 3)]
sheet = Image.new("RGB", (60 + 4 * (CW + 2), 20 + 3 * len(ARMS) * (CH + 2)), "white")
d = ImageDraw.Draw(sheet)
for c, (lab, _) in enumerate(steps):
    d.text((60 + c * (CW + 2) + 4, 4), f"step {lab}: |luma difference| x 8", fill="black")
for r, (a, n) in enumerate((a, n) for a in ARMS for n in (1, 2, 3)):
    fr = [clips[(a, n)][241][:H], clips[(a, n)][242][:H], clips[(a, n + 1)][0][:H], clips[(a, n + 1)][1][:H],
          clips[(a, n + 1)][2][:H]]
    fr = [np.asarray(f).astype(np.float32) for f in fr]
    d.text((6, 20 + r * (CH + 2) + CH // 2), f"{a} join {n}", fill="black")
    for c in range(4):
        df = np.abs(fr[c + 1] - fr[c])
        cell = np.clip(cv2.resize(df, (CW, CH), interpolation=cv2.INTER_AREA) * 8, 0, 255).astype(np.uint8)
        sheet.paste(Image.fromarray(cell), (60 + c * (CW + 2), 20 + r * (CH + 2)))
        d.text((60 + c * (CW + 2) + 4, 20 + r * (CH + 2) + 4), f"{df.mean():.2f}", fill=(255, 255, 0))
sheet.save(f"{odir}/steps.png")
print("sheets:", ", ".join(f"{odir}/join{n}.png" for n in (1, 2, 3)), f"{odir}/steps.png")
