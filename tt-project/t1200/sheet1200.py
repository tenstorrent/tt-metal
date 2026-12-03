#!/usr/bin/env python3
"""sheet1200.py [--row=NAME] [--arm=LABEL=CLIP ...] [SHEET ...]: whole-frame sheets for task #1200 (task #1186's
sheet1186.py with the arms given on the command line; main and ours all off first) (RULE.txt line 4: the rest of the picture is
the same scene on both legs). One column an arm, one line a frame, each frame scaled to 512 px wide ('banner': the
frames around the banner change; 'change': one line an arm, each frame 192 px wide). Written to
/home/smarton/fasth3/private/sulphur3/hf8-cause/tcrop/read/[ROW-]sheet-NAME.jpg. Reads clips only; python -I; fasth3-cpu."""
import subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

FFMPEG = "/usr/bin/ffmpeg"
O = Path("/home/smarton/fasth3/private/sulphur3")
C = O / "clips"
OUT = O / "hf8-cause" / "tcrop" / "read"
KEY = [0, 24, 60, 120, 200, 242]

PAIR = [("main (job 334)", O / "hf8-main" / "s3hf-ex4s-10-f8-e-s44.mp4"), ("ours, all off (job 226)", C / "s3hf-ex4s-10-f8-d-s44.mp4")]
PRE = "sheet"
_args = []
for _a in sys.argv[1:]:
    if _a.startswith("--arm="):
        _l, _c = _a[6:].split("=", 1)
        PAIR.append((_l, Path(_c)))
    elif _a.startswith("--row="):
        PRE = _a[6:] + "-sheet"
    else:
        _args.append(_a)
sys.argv[1:] = _args
SHEETS = {
    "scene": (PAIR, KEY, 512, "columns"),
    "banner": (PAIR, [60, 80, 100, 121, 160, 200], 512, "columns"),
    "change": (PAIR, [100, 108, 112, 116, 120, 124, 128, 132, 140, 160], 192, "lines"),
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
        p = OUT / f"{PRE}-{name}.jpg"
        Image.fromarray(sheet).save(p, quality=90)
        print(f"{name}: {p} {sheet.shape[1]}x{sheet.shape[0]} arms {[a for a, _ in arms]} frames {which}", flush=True)


if __name__ == "__main__":
    main()
