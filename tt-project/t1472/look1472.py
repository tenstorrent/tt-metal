#!/usr/bin/env python3
"""look1472.py FIRST.png OUTDIR TAG S=clip R=clip: the 3x crops of task 1472's rule (eyes, mouth, cheek at frames 0, 8, 24,
120, next to the start picture), cut into panels small enough to be looked at at full size:
  OUTDIR/look-<TAG>-<window>-f<frame>.png = picture | S | R (cheek: side by side; eyes and mouth: one above the other).
Nearest-neighbour 3x, so a screen pixel block is one clip pixel. Run with python -I through fasth3-cpu."""
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

W, H, Z = 1344, 768, 3
WIN = {"cheek": (740, 405, 170, 160), "mouth": (490, 600, 330, 140), "eyes": (370, 270, 440, 110)}
FR = (0, 8, 24, 120)


def grab(c):
    sel = "+".join(f"eq(n\\,{f})" for f in FR)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", c, "-vf", f"select={sel}", "-vsync", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def main():
    pic, out, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    clips = [a.split("=", 1) for a in sys.argv[4:]]
    os.makedirs(out, exist_ok=True)
    p = np.asarray(Image.open(pic).convert("RGB"))
    got = [(label, grab(c)) for label, c in clips]
    for name, (x, y, w, h) in WIN.items():
        side = name == "cheek"
        for i, f in enumerate(FR):
            tiles = [("picture", p[y:y + h, x:x + w])] + [(f"{label} {tag} f{f}", g[i][y:y + h, x:x + w]) for label, g in got]
            sheet = Image.new("RGB", (w * Z * len(tiles), h * Z) if side else (w * Z, h * Z * len(tiles)))
            d = ImageDraw.Draw(sheet)
            for k, (t, im) in enumerate(tiles):
                at = (k * w * Z, 0) if side else (0, k * h * Z)
                sheet.paste(Image.fromarray(im).resize((w * Z, h * Z), Image.NEAREST), at)
                d.rectangle((at[0], at[1], at[0] + 7 * len(t) + 6, at[1] + 14), fill=(0, 0, 0))
                d.text((at[0] + 3, at[1] + 2), t, fill=(255, 255, 0))
            sheet.save(os.path.join(out, f"look-{tag}-{name}-f{f}.png"))
    print("look", tag, "done")


main()
