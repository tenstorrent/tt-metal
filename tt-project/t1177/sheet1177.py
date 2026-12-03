#!/usr/bin/env python3
"""sheet1177.py [SHEET ...]: whole-frame sheets of task #1177 (rule lines on content: subject, layout, colours,
camera path, cuts). One column an arm, one line a frame, each frame scaled to 512 px wide (the cut sheets: one line
an arm, each frame 192 px wide). Written to /home/smarton/fasth3/private/sulphur3/tcrop/read/sheet-NAME.jpg.
Reads clips only; python -I; run through fasth3-cpu."""
import subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

FFMPEG = "/usr/bin/ffmpeg"
O = Path("/home/smarton/fasth3/private/sulphur3")
C = O / "clips"
OUT = O / "tcrop" / "read"
KEY = [0, 24, 60, 120, 200, 242]

EX4 = [("main (job 163)", C / "s3h-ex4s-10-f49-e-s44.mp4"), ("seven off (job 142)", C / "s3-ex4s-10-f49-d-s44.mp4"),
       ("tree defaults (job 156)", C / "s3-ex4s-10-f49-a-s44.mp4")]
ALLEY = [("main (job 163)", C / "s3h-alley-10-f49-e-s6.mp4"), ("seven off (job 140)", C / "s3-alley-10-f49-d-s6.mp4"),
         ("tree defaults (job 154)", C / "s3-alley-10-f49-a-s6.mp4")]
HF = [("Sulphur 3 + HyperFlow 8 (job 226)", C / "s3hf-ex4s-10-f8-d-s44.mp4"),
      ("base H3 + HyperFlow 8 (front door)", C / "beside" / "hf-ex4-i2v-10s-s44.mp4")]
LX = [("main (task 1177)", C / "s3lx-ex4s-10-f4-e-s44.mp4"), ("seven off (job 193)", C / "s3lx-ex4s-10-f4-d-s44.mp4"),
      ("tree defaults (job 192)", C / "s3lx-ex4s-10-f4-a-s44.mp4")]
SHEETS = {
    "ex4-full": (EX4, KEY, 512, "columns"),
    "alley-full": (ALLEY, KEY, 512, "columns"),
    "ex4-hf8": (HF, KEY, 512, "columns"),
    "ex4-hf8-banner": (HF, [60, 80, 100, 121, 160, 200], 512, "columns"),
    "ex4-full-cut": (EX4, [102, 103, 104, 105, 106, 112, 113, 114, 115, 116], 192, "lines"),
    "ex4-lx": (LX, KEY, 512, "columns"),
    "ex4-lx-start": (LX, [0, 1, 2, 4, 8, 12, 24, 48], 192, "lines"),
    "ex4-lx-change": (LX, [100, 104, 108, 110, 112, 114, 116, 118, 122, 130], 192, "lines"),
}


def frames(clip, which, w):
    sel = "+".join(f"eq(n\\,{i})" for i in which)
    h = int(round(w * 768 / 1344 / 2)) * 2
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(clip), "-vf", f"select='{sel}',scale={w}:{h}:flags=area", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    assert len(a) == len(which), (clip, len(a))
    return a


def tag(a, text):
    im = Image.fromarray(a.copy())
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 7 * len(text) + 8, 14), fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or list(SHEETS):
        arms, which, w, how = SHEETS[name]
        arms = [(label, clip) for label, clip in arms if clip.exists()]
        cols = []
        for label, clip in arms:
            f = frames(clip, which, w)
            cols.append([tag(f[i], f"{label} f{n}" if how == "columns" or i == 0 else f"f{n}") for i, n in enumerate(which)])
        if how == "columns":
            sheet = np.concatenate([np.concatenate([c[i] for c in cols], axis=1) for i in range(len(which))], axis=0)
        else:
            sheet = np.concatenate([np.concatenate(c, axis=1) for c in cols], axis=0)
        p = OUT / f"sheet-{name}.jpg"
        Image.fromarray(sheet).save(p, quality=90)
        print(f"{name}: {p} {sheet.shape[1]}x{sheet.shape[0]} arms {[a for a, _ in arms]} frames {which}", flush=True)


if __name__ == "__main__":
    main()
