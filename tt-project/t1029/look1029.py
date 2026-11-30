#!/usr/bin/env python3
"""look1029.py OUT.png label=clip:x:y ... : the chat agent's /home/smarton/chat-run/look.py with one change: the frames.
Its frames 60..155 (tiles 100..107) do not exist in a 4 s clip of 107 frames, so this copy reads frames A..A+95
(default A=8: frames 8..103) and shows the tiles at A+40..A+47 (frames 48..55). The rest is the same: per clip a row of
8 consecutive frames of a 96x96 crop at (x, y), 3x nearest, then the crop's frame-to-frame differences x6 around
mid-gray (7 tiles), then an x-t strip (row y+48, 96 px wide, the 96 frames). LOOK_A=<first frame> changes A."""
import os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

A = int(os.environ.get("LOOK_A", "8"))


def frames(path, a, b):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True)
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "select=between(n\\,%d\\,%d)" % (a, b), "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


out, rows = sys.argv[1], []
S, Z = 96, 3
for spec in sys.argv[2:]:
    label, rest = spec.split("=", 1)
    path, x, y = rest.rsplit(":", 2)
    x, y = int(x), int(y)
    f = frames(path, A, A + 95)[:, y:y + S, x:x + S].astype(np.float32)
    assert f.shape[0] == 96, f.shape
    tiles = [f[40 + i] for i in range(8)]
    g = f.mean(-1)
    diffs = [np.repeat(np.clip(128 + 6 * (g[41 + i] - g[40 + i]), 0, 255)[..., None], 3, -1) for i in range(7)]
    strip = f[:, S // 2, :, :]                     # (96 frames, 96 px, 3): time down, x across
    row = np.concatenate(tiles + [np.zeros((S, 6, 3))] + diffs + [np.zeros((S, 6, 3))] + [strip], 1)
    im = Image.fromarray(row.astype(np.uint8)).resize((row.shape[1] * Z, S * Z), Image.NEAREST)
    d = ImageDraw.Draw(im); d.rectangle([0, 0, 8 * len(label) + 8, 14], fill=(0, 0, 0)); d.text((4, 2), label, fill=(255, 255, 0))
    rows.append(np.asarray(im))
Image.fromarray(np.concatenate(rows, 0)).save(out)
print(out, [r.shape for r in rows])
