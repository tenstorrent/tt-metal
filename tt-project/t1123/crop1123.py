#!/usr/bin/env python3
"""crop1123.py: the temporal crops RULE.txt of task #1123 asks for, from exported clips (host CPU, python -I).

  crop1123.py pick <clip.mp4> <cell> <regions.json>
      Picks the two regions of a cell from one clip (the cell's clean end; `own:<name>` cells hold a clip's own pick)
      and stores them under <cell> in regions.json. A cell already in the file is never picked again.
      Windows: 256 px squares on a 64 px grid over frames 120-127. Texture of a window = mean Laplacian energy of
      its luma over the 8 frames; motion = mean absolute luma change between consecutive frames.
      Region A = the most textured window. Region B = the most textured window among the quarter of windows that
      move least, not overlapping A (so a clip always shows two places).
  crop1123.py cut <clip.mp4> <name> <cell> <regions.json> <out folder> [<look folder>]
      Writes <out>/crops/<name>.<A|B>.png: the region's 8 frames, cut unscaled from the decoded export, each shown
      4x nearest-neighbour, 4 across and 2 down. With a look folder also <name>.<A|B>.read.png (frames 120-123 at
      2x) and <name>.<A|B>.diff.png (the 7 frame-to-frame luma changes x8) for the AI's reading.
      Prints one JSON line with each region's frame-to-frame change and detail numbers: aids, never a verdict.
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

W, H = 1344, 768
FIRST, COUNT, SIDE, GRID = 120, 8, 256, 64


def frames(clip, picks):
    expr = "+".join(f"eq(n\\,{n})" for n in picks)
    raw = subprocess.run(
        ["/usr/bin/ffmpeg", "-hide_banner", "-loglevel", "error", "-i", clip, "-vf", f"select={expr}", "-vsync", "0",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True, stdin=subprocess.DEVNULL,
    ).stdout
    out = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(out) == len(picks), (len(out), len(picks))
    return out


def luma(rgb):
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def laplacian(y):
    return 4 * y[..., 1:-1, 1:-1] - y[..., :-2, 1:-1] - y[..., 2:, 1:-1] - y[..., 1:-1, :-2] - y[..., 1:-1, 2:]


def sheet(tiles, scale, across):
    tiles = [np.kron(t, np.ones((scale, scale, 1), np.uint8)) for t in tiles]
    rows = [np.concatenate(tiles[i : i + across], axis=1) for i in range(0, len(tiles), across)]
    return Image.fromarray(np.concatenate(rows, axis=0))


def pick(clip, cell, path):
    regions = json.load(open(path)) if os.path.exists(path) else {}
    if cell in regions:
        print(f"CROP1123 pick kept {cell}: {json.dumps(regions[cell])}")
        return
    y = luma(frames(clip, range(FIRST, FIRST + COUNT)))
    tex = np.pad((laplacian(y) ** 2).mean(0), 1)  # per pixel, over the 8 frames
    mot = np.abs(np.diff(y, axis=0)).mean(0)
    wins = []
    for top in range(0, H - SIDE + 1, GRID):
        for left in range(0, W - SIDE + 1, GRID):
            box = (slice(top, top + SIDE), slice(left, left + SIDE))
            wins.append((left, top, float(tex[box].mean()), float(mot[box].mean())))
    a = max(wins, key=lambda w: w[2])
    still = sorted(wins, key=lambda w: w[3])[: max(1, len(wins) // 4)]
    apart = [w for w in still if abs(w[0] - a[0]) >= SIDE or abs(w[1] - a[1]) >= SIDE]
    b = max(apart or still, key=lambda w: w[2])
    regions[cell] = {
        "from": os.path.basename(clip), "frames": [FIRST, FIRST + COUNT - 1], "windows": len(wins),
        "A": {"xy": [a[0], a[1]], "texture": round(a[2], 1), "motion": round(a[3], 3)},
        "B": {"xy": [b[0], b[1]], "texture": round(b[2], 1), "motion": round(b[3], 3), "apart_from_A": bool(apart)},
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(regions, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    print(f"CROP1123 pick {cell}: {json.dumps(regions[cell])}")


def cut(clip, name, cell, path, out, look=None):
    regions = json.load(open(path))[cell]
    mid = frames(clip, range(FIRST, FIRST + COUNT))
    record = {"name": name, "cell": cell, "regions_from": regions["from"], "frames": regions["frames"], "regions": {}}
    tag = "own" if cell.startswith("own:") else ""
    for region in ("A", "B"):
        x, y = regions[region]["xy"]
        tiles = [f[y : y + SIDE, x : x + SIDE] for f in mid]
        sheet(tiles, 4, 4).save(f"{out}/crops/{name}.{tag}{region}.png")
        ys = [luma(t) for t in tiles]
        record["regions"][tag + region] = {
            "xy": [x, y],
            "change": [round(float(np.abs(b - a).mean()), 3) for a, b in zip(ys, ys[1:])],
            "detail": [round(float((laplacian(v) ** 2).mean()), 1) for v in ys],
            "mean_luma": [round(float(v.mean()), 2) for v in ys],
        }
        if look:
            sheet(tiles[:4], 2, 4).save(f"{look}/{name}.{tag}{region}.read.png")
            diffs = [np.clip(np.abs(b - a) * 8, 0, 255).astype(np.uint8)[..., None].repeat(3, -1) for a, b in zip(ys, ys[1:])]
            sheet(diffs + [np.zeros_like(diffs[0])], 1, 8).save(f"{look}/{name}.{tag}{region}.diff.png")
    print("CROP1123 " + json.dumps(record))


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick(*sys.argv[2:5])
    elif sys.argv[1] == "cut":
        cut(*sys.argv[2:8])
    else:
        sys.exit(__doc__)
