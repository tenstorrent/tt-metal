#!/usr/bin/env python3
"""facesheet1448.py OUT.jpg SEED ARM[,ARM...] [FRAMES]: one 3x crop sheet of the face scene, at most 1600 px wide.
Columns: the start picture, then each arm's clip of that seed (lossless frames of srv-fafl-10-<token>-s<seed>.yuv).
Rows: the eye on the picture's right, the right mouth corner with its fold, at each frame, and the cheek at the last.
Each crop follows its feature (template match of the start picture's own crop within +-64 px on blurred luma), so a
head move does not slide the feature out; the cell label gives arm, frame, the shift found and the match score.
Run with python -I."""
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

W, H, Z = 1344, 768, 3
OUT = "/home/smarton/fasth3/data/t1448/out/srv"
TOK = {"S": "f4-eu", "F": "f3r1-2e", "X": "f2r2-2e", "A": "f3r2-2e", "B": "f4r1-2e", "L": "f3r1-al", "R": "f3-eu"}
BOX = {"eye": (678, 272, 104, 72), "mouth": (690, 585, 104, 115), "cheek": (790, 430, 104, 70)}
out, seed, arms = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
frames = [int(f) for f in (sys.argv[4] if len(sys.argv) > 4 else "24,120").split(",")]


def rgb(fr):
    y = fr[:H].astype(np.float32)
    u = cv2.resize(fr[H:H + H // 4].reshape(H // 2, W // 2), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) - 128
    v = cv2.resize(fr[H + H // 4:].reshape(H // 2, W // 2), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) - 128
    c = 1.164 * (y - 16)
    return np.clip(np.stack([c + 1.596 * v, c - 0.392 * u - 0.813 * v, c + 2.017 * u], -1), 0, 255).astype(np.uint8)


def luma(a):
    return cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2.0)


pic = np.asarray(Image.open(f"{OUT}/fa-first.png").convert("RGB"))
pl = luma(pic)


def crop(img, box, track):
    x, y, w, h = box
    dx = dy = 0
    score = 1.0
    if track:
        S = 64
        x0, y0 = max(x - S, 0), max(y - S, 0)
        area = luma(img)[y0:min(y + h + S, H), x0:min(x + w + S, W)]
        res = cv2.matchTemplate(area, pl[y:y + h, x:x + w], cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        dx, dy = x0 + loc[0] - x, y0 + loc[1] - y
    c = img[y + dy:y + dy + h, x + dx:x + dx + w]
    return Image.fromarray(c).resize((w * Z, h * Z), Image.LANCZOS), dx, dy, score


rows = [("eye", f) for f in frames] + [("mouth", f) for f in frames] + [("cheek", frames[-1])]
cols = ["start"] + arms
gap = 6
sheet = Image.new("RGB", (len(cols) * 104 * Z + (len(cols) - 1) * gap, sum(BOX[k][3] * Z + gap for k, _ in rows)), "black")
clips = {a: np.memmap(f"{OUT}/srv-fafl-10-{TOK[a]}-s{seed}.yuv", np.uint8, "r").reshape(-1, H * 3 // 2, W) for a in arms}
d = ImageDraw.Draw(sheet)
yy = 0
for k, f in rows:
    for i, a in enumerate(cols):
        img = pic if a == "start" else rgb(np.asarray(clips[a][f]))
        c, dx, dy, sc = crop(img, BOX[k], a != "start")
        xx = i * (104 * Z + gap)
        sheet.paste(c, (xx, yy))
        t = "start picture" if a == "start" else f"{a} s{seed} f{f} {dx:+d},{dy:+d} m{sc:.2f}"
        d.rectangle([xx, yy, xx + 6 * len(t) + 6, yy + 13], fill="black")
        d.text((xx + 3, yy + 1), t, fill="white")
    yy += BOX[k][3] * Z + gap
sheet.save(out, quality=93)
print(out, sheet.size)
