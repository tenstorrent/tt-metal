"""t997: a closer look at one pair of the v1tm025 re-run: one window of dense and default at several frames.

A pair the look flags at one moment (a soft label, a doubled object) is read over the frames around it, so a blur of
motion or a different timing of the same move is told from a flaw that stays.
  closer025.py <cell> <seed> <x0> <y0> <frame> [<frame> ...]
The window is 672x384 from (x0, y0) of the 1344x768 frame, shown at full size; rows are the frames, columns dense and
default. Writes <sheet>/m025/closer/<cell>_s<seed>.jpg and prints its path.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t997/closer025.py ...
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, CW, CH = 1344, 768, 672, 384
CLIPS = Path("/home/smarton/fasth3/data/t979/out-land-bc83f80b9d3c")
OUT = Path("/home/smarton/fasth3/private/sol-mystic-ref-sheet/m025/closer")
FONT = ImageFont.load_default(size=22)


def frames(mp4, picks):
    pick = "+".join(f"eq(n\\,{n})" for n in picks)
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", str(mp4), "-an", "-vf", f"select={pick}", "-vsync", "0",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.uint8).reshape(-1, H, W, 3)


def main():
    cell, seed, x0, y0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    picks = sorted(int(n) for n in sys.argv[5:])
    arms = ("dense", "default")
    sheet = Image.new("RGB", (CW * len(arms), CH * len(picks)))
    for c, arm in enumerate(arms):
        got = frames(CLIPS / cell / f"{arm}_s{seed}.mp4", picks)
        for r, n in enumerate(picks[: len(got)]):
            sheet.paste(Image.fromarray(got[r][y0 : y0 + CH, x0 : x0 + CW]), (c * CW, r * CH))
            ImageDraw.Draw(sheet).text((c * CW + 6, r * CH + 4), f"{arm}, frame {n}", font=FONT, fill=(255, 255, 0),
                                       stroke_width=3, stroke_fill=(0, 0, 0))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{cell}_s{seed}.jpg"
    sheet.save(path, quality=92)
    print(path)


if __name__ == "__main__":
    main()
