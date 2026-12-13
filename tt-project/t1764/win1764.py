#!/usr/bin/env python
"""Window check of the bright gain on the owl scene (task 1764): mean luma of fixed still windows against the
start picture, both adapters, from the local encodes. A second, simpler read beside dark.py's fit.
usage: win1764.py <enc dir> <start picture> <out dir>"""
import subprocess, sys, os, glob
import numpy as np
from PIL import Image

enc, pic, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
WIN = {  # x, y, w, h on the 1344x768 picture; thr: only pixels at least this bright in the picture
    "car door (white)": (960, 495, 60, 105, 0),
    "sign letters (white)": (578, 8, 240, 82, 200),
    "sky top right": (1250, 0, 90, 60, 0),
    "wall (grey)": (200, 10, 300, 40, 0),
    "awning (green)": (300, 90, 270, 45, 0),
}
P = np.asarray(Image.open(pic).convert("L"), dtype=np.float32)


def frames(clip, n):
    want = [0, 24, 120, n - 1]
    d = os.path.join(out, os.path.basename(clip)[:-4])
    os.makedirs(d, exist_ok=True)
    sel = "+".join("eq(n\\,%d)" % f for f in sorted(set(want)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-vf", "select=" + sel, "-vsync", "0",
                    os.path.join(d, "f%d.png")], check=True)
    got = {}
    for i, f in enumerate(sorted(set(want))):
        got[f] = Image.open(os.path.join(d, "f%d.png" % (i + 1))).convert("RGB")
    return got


for clip in sorted(glob.glob(os.path.join(enc, "*.mp4"))):
    name = os.path.basename(clip)[:-4]
    n = int(os.environ.get("WIN1764_N", 0)) or (243 if "-n243-" in name else 124)  # WIN1764_N: clips whose name has no length (Console)
    fr = frames(clip, n)
    print(name)
    for w, (x, y, ww, hh, thr) in WIN.items():
        p = P[y:y + hh, x:x + ww]
        m = p >= thr
        row = []
        for f in sorted(fr):
            a = np.asarray(fr[f].convert("L"), dtype=np.float32)[y:y + hh, x:x + ww]
            row.append("f%d %+.2f" % (f, float(a[m].mean() - p[m].mean())))
        print("   %-22s picture %6.1f | frame minus picture: %s" % (w, float(p[m].mean()), "  ".join(row)))
    # strip for the eye: picture | f0 | f120 | last of the car door and its logo
    box = (900, 420, 1300, 660)
    tiles = [Image.open(pic).convert("RGB").crop(box)] + [fr[f].crop(box) for f in (0, 120, n - 1)]
    s = Image.new("RGB", (400 * 4, 240))
    for i, t in enumerate(tiles):
        s.paste(t, (400 * i, 0))
    s.save(os.path.join(out, name + ".strip.jpg"), quality=90)
    # last minus first, x8 around mid grey, whole frame at half size
    a0 = np.asarray(fr[0].convert("L"), dtype=np.float32)
    a1 = np.asarray(fr[n - 1].convert("L"), dtype=np.float32)
    d = np.clip(128 + 8 * (a1 - a0), 0, 255).astype(np.uint8)
    Image.fromarray(d).resize((672, 384)).save(os.path.join(out, name + ".last-minus-first-x8.jpg"), quality=85)
