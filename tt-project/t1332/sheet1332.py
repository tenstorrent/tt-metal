#!/usr/bin/env python3
"""Task 1332: the sheets of RULE-OLDEROS-FUR.txt (F3 and F6). CPU only; run through harness/bin/fasth3-cpu, python -I.

  sheet1332.py fur OUT_STEM LABEL=CLIP.mp4...
      one sheet a frame (8, 24, 120), OUT_STEM-f<frame>.jpg: the fur window BOX 100,330,320,240 (x 100-420, y 330-570
      of 1344x768) of every clip at 2x (nearest neighbour), three tiles a row, in the order given
  sheet1332.py first OUT.jpg SERVED.mp4 ARM.mp4
      frames 0-11 of the subject window (x 64-512, y 256-640) at native size: served on top, the arm below,
      frames 0-5 then frames 6-11
A clip of another size than 1344x768 has the window scaled as the chat's perframe.py does.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FUR = (100, 330, 320, 240)  # x, y, w, h: the fur window of the 06:30 PST order (message id 3206)
SUBJECT = (64, 256, 448, 384)
FUR_FRAMES = (8, 24, 120)


def size(clip):
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height", "-of", "json", str(clip)], capture_output=True, text=True,
                                  check=True).stdout)["streams"][0]
    return int(s["width"]), int(s["height"])


def frames(clip, box, pick):
    """RGB crops of the frames in pick (sorted frame numbers) of one clip; box in 1344x768 units."""
    w, h = size(clip)
    x, y, bw, bh = box
    x, bw, y, bh = x * w // 1344, bw * w // 1344, y * h // 768, bh * h // 768
    sel = "+".join(f"eq(n\\,{t})" for t in pick)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(clip), "-vf",
                          f"select='{sel}',crop={bw}:{bh}:{x}:{y}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt",
                          "rgb24", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, bh, bw, 3)
    assert len(a) == len(pick), (clip, len(a), pick)
    return [Image.fromarray(f) for f in a]


def tag(d, xy, text):
    box = d.textbbox(xy, text)
    d.rectangle((box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2), fill="black")
    d.text(xy, text, fill="white")


def cmd_fur(stem, items):
    cell, pad, cols = (FUR[2] * 2, FUR[3] * 2), 4, 3
    got = []
    for item in items:
        label, clip = item.split("=", 1)
        got.append((label, frames(clip, FUR, FUR_FRAMES)))
    rows = -(-len(got) // cols)
    for j, t in enumerate(FUR_FRAMES):
        sheet = Image.new("RGB", (cols * (cell[0] + pad), rows * (cell[1] + pad)), "white")
        d = ImageDraw.Draw(sheet)
        for i, (label, ims) in enumerate(got):
            at = ((i % cols) * (cell[0] + pad), (i // cols) * (cell[1] + pad))
            sheet.paste(ims[j].resize(cell, Image.NEAREST), at)
            tag(d, (at[0] + 6, at[1] + 6), f"{label}  frame {t}  2x")
        dst = Path(f"{stem}-f{t}.jpg")
        sheet.save(dst, quality=93)
        print("fur sheet", dst, sheet.size, flush=True)


def cmd_first(dst, served, arm):
    pick = list(range(12))
    a, b = frames(served, SUBJECT, pick), frames(arm, SUBJECT, pick)
    w, h, pad = SUBJECT[2], SUBJECT[3], 4
    sheet = Image.new("RGB", (6 * (w + pad), 4 * (h + pad)), "white")
    d = ImageDraw.Draw(sheet)
    for t in pick:
        for k, (name, ims) in enumerate((("served", a), ("arm", b))):
            at = ((t % 6) * (w + pad), ((t // 6) * 2 + k) * (h + pad))
            sheet.paste(ims[t], at)
            tag(d, (at[0] + 6, at[1] + 6), f"{name} frame {t}")
    sheet.save(dst, quality=90)
    print("first sheet", dst, sheet.size, flush=True)


def main(argv):
    if argv and argv[0] == "fur":
        cmd_fur(argv[1], argv[2:])
    elif argv and argv[0] == "first":
        cmd_first(argv[1], argv[2], argv[3])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
