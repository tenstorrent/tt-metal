#!/usr/bin/env python3
"""Task 1462: the head dip (row R1 of /home/smarton/fasth3/private/head-dip/RULE.txt, Addendum 9) on task 1342's
clips of the card's request, read again with task 1431's measure (tt-project/t1324/measure1324.py: search, the
same window and decode), and the frame 0-8 head crops of the reference beside its twins.

  look1462.py <out folder> <label>=<clip.mp4> ...

Writes <out>/rows1462.json (dy of frames 1..12 at 24 px, D, D12) and <out>/look-head-f0-8.jpg (one row a clip,
frames 0..8, the head window drawn where frame 0 has it, 2x nearest; nothing sharpened). No frame file is kept.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t1324"))
import measure1324 as m  # noqa: E402

W, H, N = m.W, m.H, m.KEEP
X0, Y0, BW, BH = m.HEAD
PAD = 56


def decode(mp4, pix):
    cmd = ["ffmpeg", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0", "-frames:v", str(N),
           "-vf", f"scale=flags={m.ACC}", "-f", "rawvideo", "-pix_fmt", pix, "-"]
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows, strips = {}, []
    for arg in sys.argv[2:]:
        label, mp4 = arg.split("=", 1)
        r = m.reading(m.planes(decode(mp4, "yuv420p"), W, H))["r24"]
        dy = [r["shift"][str(t)][1] for t in range(1, N)]
        rows[label] = {"clip": mp4, "dy_1_12": dy, "dx_1_12": [r["shift"][str(t)][0] for t in range(1, N)],
                       "D": r["D"], "D12": max(0, max(dy)), "edge": r["edge"]}
        rgb = np.frombuffer(decode(mp4, "rgb24"), np.uint8).reshape(-1, H, W, 3)
        cells = []
        for t in range(9):
            im = Image.fromarray(rgb[t][Y0 - PAD:Y0 + BH + PAD, X0 - PAD:X0 + BW + PAD])
            im = im.resize((im.width * 2, im.height * 2), Image.NEAREST)
            d = ImageDraw.Draw(im)
            d.rectangle([PAD * 2, PAD * 2, (PAD + BW) * 2, (PAD + BH) * 2], outline=(255, 255, 0))
            d.text((6, 4), f"{label} f{t} dy {0 if t == 0 else dy[t - 1]}", fill=(255, 255, 255))
            cells.append(np.asarray(im))
        strips.append(np.concatenate(cells, axis=1))
        print(label, "D", r["D"], "dy 1..12", dy, flush=True)
    Image.fromarray(np.concatenate(strips, axis=0)).save(out / "look-head-f0-8.jpg", quality=92)
    (out / "rows1462.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
