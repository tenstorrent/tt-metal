#!/usr/bin/env python3
"""task 1443: the looks that come before the rows (RULE.txt, T5 and T6).
usage: looks1443.py head <rows.jsonl> <sheet.png> "<name>=<clip.mp4>" ...
           per clip the head window's shift in frames 1..12 against the clip's own frame 0 (task 1324's reading:
           window (240,328,224,208), whole pixels, dy > 0 is down, searched 24 px and 48 px each way) and
           D = largest dy over frames 1..8 (a clip ducks at D >= 3 px), on the export; one JSON line a clip, a name
           already in the file is skipped. The sheet: one row a clip, the head window of frames 0..8 at 2x (nearest).
       looks1443.py diff <sheet.png> <frames, e.g. 8,24,48,96> "<name>=<clip.mp4>" ...
           one column a clip, one row a frame n: |frame n+1 - frame n| x8 of the luma, whole frame at half size; a last
           row with the mean of |frame n+1 - frame n| over frames 8..last, x8: where a clip moves or flickers.
Run with the shared python_env's python -I through fasth3-cpu."""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1324")
import measure1324 as m  # noqa: E402  (HEAD, KEEP, planes, reading)

FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
LB = 20


def size(clip):
    s = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", clip], capture_output=True, text=True, check=True).stdout.strip().split(",")
    return int(s[0]), int(s[1])


def raw(clip, fmt, n=None):
    cmd = ["ffmpeg", "-v", "error", "-threads", "4", "-i", clip] + (["-frames:v", str(n)] if n else [])
    return subprocess.run(cmd + ["-f", "rawvideo", "-pix_fmt", fmt, "-"], capture_output=True, check=True).stdout


def head(out, sheet, items):
    have = {json.loads(l)["name"] for l in open(out) if l.strip()} if os.path.exists(out) else set()
    x, y, w, h = m.HEAD
    im = Image.new("RGB", (9 * 2 * w, len(items) * (2 * h + LB)), "black")
    dr = ImageDraw.Draw(im)
    for r, it in enumerate(items):
        name, clip = it.split("=", 1)
        cw, ch = size(clip)
        if name not in have:
            got = m.reading(m.planes(raw(clip, "yuv420p", m.KEEP), cw, ch))
            row = {"name": name, "clip": clip, "D": got["r24"]["D"], "D48": got["r48"]["D"],
                   "edge": got["r24"]["edge"], "shift": got["r24"]["shift"]}
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        a = np.frombuffer(raw(clip, "rgb24", 9), np.uint8).reshape(-1, ch, cw, 3)
        s = cw / 1344
        for t in range(min(9, len(a))):
            x0, y0, x1, y1 = (int(round(v * s)) for v in (x, y, x + w, y + h))
            tile = Image.fromarray(a[t][y0:y1, x0:x1]).resize((2 * w, 2 * h), Image.NEAREST)
            im.paste(tile, (t * 2 * w, r * (2 * h + LB) + LB))
            dr.text((t * 2 * w + 4, r * (2 * h + LB) + 2), f"{name} frame {t}", fill="white", font=FONT)
    im.save(sheet)
    print(sheet, im.size)


def diff(sheet, frames, items):
    TW, TH = 672, 384
    im = Image.new("RGB", (len(items) * TW, (len(frames) + 1) * (TH + LB)), "black")
    dr = ImageDraw.Draw(im)
    for c, it in enumerate(items):
        name, clip = it.split("=", 1)
        cw, ch = size(clip)
        Y = np.frombuffer(raw(clip, "gray"), np.uint8).reshape(-1, ch, cw)
        for r, n in enumerate(frames + ["mean"]):
            if n == "mean":
                d = np.mean([np.abs(Y[i + 1].astype(np.int16) - Y[i]) for i in range(8, len(Y) - 1)], axis=0)
                text = f"{name} mean |f(n+1)-f(n)| x8, frames 8..{len(Y) - 1}"
            elif n + 1 < len(Y):
                d = np.abs(Y[n + 1].astype(np.int16) - Y[n])
                text = f"{name} |f{n + 1}-f{n}| x8"
            else:
                continue
            tile = Image.fromarray(np.clip(d * 8, 0, 255).astype(np.uint8)).resize((TW, TH), Image.BILINEAR)
            im.paste(tile, (c * TW, r * (TH + LB) + LB))
            dr.text((c * TW + 4, r * (TH + LB) + 2), text, fill="white", font=FONT)
    im.save(sheet)
    print(sheet, im.size)


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[1] == "head":
        head(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif len(sys.argv) > 4 and sys.argv[1] == "diff":
        diff(sys.argv[2], [int(v) for v in sys.argv[3].split(",")], sys.argv[4:])
    else:
        sys.exit(__doc__)
