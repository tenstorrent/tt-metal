#!/usr/bin/env python3
"""event1239.py: what the leaves-window gap of the tip's seven-off clip is made of (task #1239; host CPU; beside the rule).

RULE-TVM.txt orders the look before a number counts. The frame-by-frame series (look/leaves-series.png) puts the whole
gap in frames 32 to 53. This reads that span:
  look/leaves-event-sheet.jpg  a row a clip, frames 30, 32, ... 56: the region x 0-447, y 270-525 (the leaves window is
                               its left 192 columns, top 192 rows, drawn as a white frame), so what enters the window shows.
  measure/event.json           the leaves-window number of each clip (a) as the rule has it, (b) with the window's
                               bottom-right corner left out (window x 128-191, y 144-191: where the hand enters),
                               (c) with frames 30 to 55 left out. (b) and (c) are not the rule's numbers.
Run with `python -I` from another folder than the clips, through fasth3-cpu."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stop1239 as S  # noqa: E402

M = S.M
X0, Y0, W, H = 0, 270, 448, 256
CORNER = (128, 144)  # window x from, y from: the box to the window's bottom-right corner
SPAN = (30, 56)


def region(clip, frames):
    cmd = [M.FFMPEG, "-v", "error", "-i", str(clip), "-vf", f"crop={W}:{H}:{X0}:{Y0}", "-frames:v", str(frames),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.uint8).reshape(-1, H, W, 3)


def main():
    C = S.clips()
    side = M.WINDOWS["leaves"][2]
    picks = list(range(SPAN[0], SPAN[1] + 1, 2))
    sheet = Image.new("RGB", (len(picks) * W // 2, len(C) * H // 2))
    out = {}
    for r, (k, (clip, _)) in enumerate(C.items()):
        g = S.gray(clip)
        cut = S.cut_of(g)
        x0, y0, _ = M.WINDOWS["leaves"]
        d = np.diff(g[24:cut, y0 : y0 + side, x0 : x0 + side], axis=0)
        d = np.abs(d - d.mean((1, 2), keepdims=True))
        keep = np.ones((side, side), bool)
        keep[CORNER[1] :, CORNER[0] :] = False
        per = d.mean((1, 2))
        frames = np.arange(24, cut - 1)  # d[i] is the change from frame 24+i to 25+i
        outside = (frames < SPAN[0]) | (frames >= SPAN[1])
        out[k] = {"cut": cut, "rule": round(float(per.mean()), 3),
                  "corner_left_out": round(float(d[:, keep].mean()), 3),
                  "corner_only": round(float(d[:, ~keep].mean()), 3),
                  "frames_30_55_left_out": round(float(per[outside].mean()), 3),
                  "frames_30_55_only": round(float(per[~outside].mean()), 3)}
        f = region(clip, SPAN[1] + 1)
        for c, t in enumerate(picks):
            im = Image.fromarray(f[t]).resize((W // 2, H // 2), Image.LANCZOS)
            ImageDraw.Draw(im).rectangle([0, 0, side // 2 - 1, side // 2 - 1], outline=(255, 255, 255))
            sheet.paste(S.labelled(im, f"{k} f{t}"), (c * W // 2, r * H // 2))
        print("EVENT", k, json.dumps(out[k]), flush=True)
    (S.O / "look").mkdir(exist_ok=True)
    sheet.save(S.O / "look" / "leaves-event-sheet.jpg", quality=92)
    (S.O / "measure" / "event.json").write_text(json.dumps(
        {"window": "leaves", "corner": f"window x {CORNER[0]}-{side - 1}, y {CORNER[1]}-{side - 1}", "span": list(SPAN),
         "clips": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
