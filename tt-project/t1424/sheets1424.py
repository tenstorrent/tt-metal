#!/usr/bin/env python3
"""task 1424: the 2x crops sheet of the fur window (BOX=100,330,320,240), nearest neighbour, no resampling.
usage: sheets1424.py <out.png> <frames, e.g. 8,24,96> "<label>=<clip>" ...
One row per frame: the start picture's window, then each clip's; a last row with |frame 9 - frame 8| x8 of each clip.
A clip shorter than a frame leaves that tile black. Run with the shared python_env's python -I through fasth3-cpu."""
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PIC = "/home/smarton/chat-run/chili/ex4-first.jpg"
FUR = (100, 330, 320, 240)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
LB = 20


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def grab(clip, frames):
    s = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", clip], capture_output=True, text=True, check=True).stdout.strip().split(",")
    w, h = int(s[0]), int(s[1])
    sel = "+".join(rf"eq(n\,{f})" for f in frames)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", clip, "-vf", f"select='{sel}'", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    return dict(zip(frames, a))  # frames past the clip's end are absent


def crop(a):
    s = a.shape[1] / 1344
    x, y, w, h = (int(round(v * s)) for v in FUR)
    t = Image.fromarray(a[y:y + h, x:x + w])
    return t.resize((640, 480), Image.NEAREST)


out, frames, items = sys.argv[1], [int(f) for f in sys.argv[2].split(",")], sys.argv[3:]
pic = np.asarray(cover(Image.open(PIC).convert("RGB"), 1344, 768))
want = sorted(set(frames) | {8, 9})
clips = [(it.split("=", 1)[0], grab(it.split("=", 1)[1], want)) for it in items]
cols = 1 + len(clips)
im = Image.new("RGB", (cols * 640, (len(frames) + 1) * (480 + LB)), "black")
dr = ImageDraw.Draw(im)
for r, f in enumerate(frames + ["d"]):
    y = r * (480 + LB)
    if f != "d":
        dr.text((4, y + 2), "start picture", fill="white", font=FONT)
        im.paste(crop(pic), (0, y + LB))
    for c, (label, g) in enumerate(clips, 1):
        if f == "d":
            d = np.abs(g[9].astype(np.int16) - g[8].astype(np.int16))
            tile, text = crop(np.clip(d * 8, 0, 255).astype(np.uint8)), f"{label} |f9-f8| x8"
        elif f in g:
            tile, text = crop(g[f]), f"{label} frame {f}"
        else:
            continue
        dr.text((c * 640 + 4, y + 2), text, fill="white", font=FONT)
        im.paste(tile, (c * 640, y + LB))
im.save(out)
print(out, im.size)
