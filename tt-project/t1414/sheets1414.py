#!/usr/bin/env python3
"""task 1414: the sheets of RULE-POSTSTEP.txt (the AI look's sheets and the crops sheets for people).
usage: sheets1414.py look <seed> <arm>... | sign | crops <seed>...
Look sheet: control | arm | TT Console; the centre 256x192 of the fur window (BOX=100,330,320,240) at 2x, frames 8 and 24,
and |frame 9 - frame 8| x8 of the same crop. A 1614x922 arm shows the same scene area at the same 512x384."""
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = "/home/smarton/fasth3/data/t1414"
OUT = "/home/smarton/fasth3/private/blur-olderos/poststep/sheets"
PIC = "/home/smarton/chat-run/chili/ex4-first.jpg"
ARMS = "K U A1 A2 A3 B1 B2 B3 B2g6 C H HA2 HC".split()
NAME = {"K": "control (no filter)", "U": "U: x1.2 lanczos", "A1": "A1: x1.2 + cas 0.4", "A2": "A2: x1.2 + cas 0.67",
        "A3": "A3: x1.2 + cas 0.9", "B1": "B1: A1 + grain 3", "B2": "B2: A2 + grain 3", "B3": "B3: A3 + grain 3",
        "B2g6": "B2g6: A2 + grain 6", "C": "C: cas 0.67 at 1344x768", "H": "H: hqdn3d (serving today)",
        "HA2": "HA2: hqdn3d, then A2", "HC": "HC: hqdn3d, then C"}
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
LB = 22
_cache = {}


def grab(clip):
    if clip not in _cache:
        s = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", clip], capture_output=True, text=True, check=True).stdout.strip().split(",")
        w, h = int(s[0]), int(s[1])
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", clip, "-vf", r"select='eq(n\,8)+eq(n\,9)+eq(n\,24)'",
                              "-vsync", "0", "-frames:v", "3", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        a = np.frombuffer(raw, np.uint8).reshape(3, h, w, 3)
        _cache[clip] = {8: a[0], 9: a[1], 24: a[2]}
    return _cache[clip]


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def crop(a, win, size):
    """win = x, y, w, h in 1344x768 units; a = any frame size."""
    s = a.shape[1] / 1344
    x, y, w, h = (int(round(v * s)) for v in win)
    return Image.fromarray(a[y:y + h, x:x + w]).resize(size, Image.LANCZOS)


def diff(c, win, size):
    g = [np.asarray(Image.fromarray(c[i]).convert("L"), dtype=np.float32) for i in (8, 9)]
    d = np.clip(np.abs(g[1] - g[0]) * 8, 0, 255).astype(np.uint8)
    return crop(np.stack([d] * 3, -1), win, size)


def sheet(path, tiles, cols):
    tw, th = tiles[0][1].size
    rows = math.ceil(len(tiles) / cols)
    im = Image.new("RGB", (cols * tw, rows * (th + LB)), "black")
    dr = ImageDraw.Draw(im)
    for i, (label, t) in enumerate(tiles):
        x, y = (i % cols) * tw, (i // cols) * (th + LB)
        dr.text((x + 4, y + 2), label, fill="white", font=FONT)
        im.paste(t, (x, y + LB))
    im.save(path, quality=95, subsampling=0)
    print(path, im.size)


def clip(seed, arm):
    return f"/home/smarton/chat-run/cb/b1/ttc-s{seed}.mp4" if arm == "TTC" else f"{D}/s{seed}/{arm}.mp4"


LOOK = (132, 354, 256, 192)
FUR = (100, 330, 320, 240)
SIGN = (1150, 300, 192, 192)
mode = sys.argv[1]
if mode == "look":
    seed = sys.argv[2]
    for arm in sys.argv[3:]:
        tiles = []
        for f in (8, 24, "d"):
            for a in ("K", arm, "TTC"):
                c = grab(clip(seed, a))
                name = "TT Console" if a == "TTC" else NAME[a]
                if f == "d":
                    tiles.append((f"{name} |f9-f8| x8", diff(c, LOOK, (512, 384))))
                else:
                    tiles.append((f"{name}  seed {seed} frame {f}", crop(c[f], LOOK, (512, 384))))
        sheet(f"{OUT}/look-{arm}-s{seed}.jpg", tiles, 3)
elif mode == "sign":
    pic = np.asarray(cover(Image.open(PIC).convert("RGB"), 1344, 768))
    tiles = [("start picture", crop(pic, SIGN, (384, 384)))]
    for a in ARMS + ["TTC"]:
        tiles.append((("TT Console" if a == "TTC" else NAME[a]) + " s44 f24", crop(grab(clip("44", a))[24], SIGN, (384, 384))))
    sheet(f"{OUT}/sign-s44-f24.jpg", tiles, 4)
    tiles = []
    for a in ARMS + ["TTC"]:
        tiles.append((("TT Console" if a == "TTC" else NAME[a]) + " |f9-f8| x8", diff(grab(clip("44", a)), SIGN, (384, 384))))
    sheet(f"{OUT}/sign-s44-diff.jpg", tiles, 4)
elif mode == "crops":
    pic = np.asarray(cover(Image.open(PIC).convert("RGB"), 1344, 768))
    for seed in sys.argv[2:]:
        for f in (8, 24):
            tiles = [("start picture", crop(pic, FUR, (640, 480)))]
            for a in ARMS + ["TTC"]:
                tiles.append((("TT Console" if a == "TTC" else NAME[a]) + f"  seed {seed} frame {f}", crop(grab(clip(seed, a))[f], FUR, (640, 480))))
            sheet(f"{OUT}/crops-s{seed}-f{f}.jpg", tiles, 5)
