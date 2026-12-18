#!/usr/bin/env python3
"""Task 2083 look: key off against key on at two marks.  look2083.py <off.yuv> <on.yuv> <tag> <out dir>
<tag>-edit-f<b>.png: the off frame b (half size) beside |on - off| x16 of it: where the key edits.
<tag>-<box>-f<b>.png: the moving character's box at frames b-1, b, b+1: rows key off, key on, |on - off| x16."""
import sys
import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
FS = W * H * 3 // 2
BOXES = {"hedgehog": (150, 560, 330, 700), "rabbit": (800, 1150, 300, 700)}
off, on = (np.memmap(p, np.uint8, "r") for p in sys.argv[1:3])
tag, out = sys.argv[3:5]


def rgb(clip, t, box=None):
    f = np.asarray(clip[t * FS : (t + 1) * FS])
    img = Image.frombytes(
        "YCbCr",
        (W, H),
        np.dstack(
            [
                f[: W * H].reshape(H, W),
                f[W * H : W * H * 5 // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1),
                f[W * H * 5 // 4 :].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1),
            ]
        ).tobytes(),
    ).convert("RGB")
    return img if box is None else img.crop((box[0], box[2], box[1], box[3]))


def diff(t, box=None):
    a = np.asarray(off[t * FS : t * FS + W * H]).reshape(H, W).astype(np.int16)
    b = np.asarray(on[t * FS : t * FS + W * H]).reshape(H, W).astype(np.int16)
    img = Image.fromarray(np.clip(np.abs(a - b) * 16, 0, 255).astype(np.uint8)).convert("RGB")
    return img if box is None else img.crop((box[0], box[2], box[1], box[3]))


for b in (17, 119):
    sheet = Image.new("RGB", (W, H // 2 + 16), "black")
    sheet.paste(rgb(off, b).resize((W // 2, H // 2)), (0, 16))
    sheet.paste(diff(b).resize((W // 2, H // 2)), (W // 2, 16))
    ImageDraw.Draw(sheet).text((4, 2), f"{tag} frame {b}: key off | abs(key on - key off) x16", fill="white")
    sheet.save(f"{out}/{tag}-edit-f{b}.png")
    for name, box in BOXES.items():
        bw, bh = box[1] - box[0], box[3] - box[2]
        sheet = Image.new("RGB", (bw * 3 + 8, bh * 3 + 16 + 8), "black")
        for col, t in enumerate((b - 1, b, b + 1)):
            for row, img in enumerate((rgb(off, t, box), rgb(on, t, box), diff(t, box))):
                sheet.paste(img, (col * (bw + 4), 16 + row * (bh + 4)))
        ImageDraw.Draw(sheet).text(
            (4, 2), f"{tag} {name} frames {b-1}, {b}, {b+1}: rows key off, key on, abs diff x16", fill="white"
        )
        sheet.save(f"{out}/{tag}-{name}-f{b}.png")
