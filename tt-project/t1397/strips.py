#!/usr/bin/env python3
"""strips.py (task 1397): frame-difference strips around one chunk start, one row a clip. Read only on the clips.
A cell is |Y[t+1] - Y[t]| of a 192x192 window times GAIN (white = 255/GAIN grey levels), for the transitions
t = F-3 .. F+4 in the decode's frame numbers (F = 17k, the chunk start; F-1 > F is the chunk step). Each cell
carries its mean in grey levels. usage: strips.py OUT.png F WINDOW(sign|leaves|x,y) GAIN LABEL:OFF:PATH ..."""
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

out, F, wname, gain = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
rows = [a.split(":", 2) for a in sys.argv[5:]]
S = 192
xy = {"sign": (1150, 300), "leaves": (0, 270)}.get(wname) or tuple(int(v) for v in wname.split(","))
LM, TM = 250, 34
tl = list(range(F - 3, F + 5))
img = Image.new("L", (LM + S * len(tl) + len(tl), TM + (S + 1) * len(rows)), 0)
dr = ImageDraw.Draw(img)
dr.text((4, 2), f"window {wname} {xy[0]},{xy[1]},{S}  x{gain:g}", fill=255)
dr.text((4, 16), f"chunk start F={F}", fill=255)
for j, t in enumerate(tl):
    tag = "CHUNK STEP" if t == F - 1 else ("fade" if F <= t <= F + 4 else "plain")
    dr.text((LM + j * (S + 1) + 4, 2), f"{t}>{t + 1}", fill=255)
    dr.text((LM + j * (S + 1) + 4, 16), tag, fill=255)
for i, (label, off, path) in enumerate(rows):
    off = int(off)
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                         "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip().split(",")
    W, H = int(pr[0]), int(pr[1])
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vf",
                        f"select='between(n,{tl[0] + off},{tl[-1] + 1 + off})',format=gray", "-vsync", "0",
                        "-f", "rawvideo", "-"], capture_output=True)
    a = np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W)[:, xy[1] : xy[1] + S, xy[0] : xy[0] + S].astype(np.int16)
    y0 = TM + i * (S + 1)
    for k, part in enumerate(label.split("|")):
        dr.text((4, y0 + 4 + 14 * k), part, fill=255)
    for j in range(len(tl)):
        ad = np.abs(a[j + 1] - a[j])
        img.paste(Image.fromarray(np.clip(ad * gain, 0, 255).astype(np.uint8)), (LM + j * (S + 1), y0))
        dr.rectangle((LM + j * (S + 1), y0, LM + j * (S + 1) + 40, y0 + 12), fill=0)
        dr.text((LM + j * (S + 1) + 2, y0), f"{ad.mean():.2f}", fill=255)
img.save(out)
print("STRIP", out, img.size)
