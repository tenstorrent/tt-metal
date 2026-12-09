#!/usr/bin/env python3
"""t1644: one "swim map" a cell and seed, for the look rule A6 asks ("a cell that swims in the difference video does
not hold"). Source: the people's pair <cell>-off-on.mp4 (OFF left, ON right, each over its own frame-to-frame
difference video). The lower panels (the two difference videos) are averaged over each quarter of the clip (a still
background stays black, one that moves all the time glows), x3 gain, the four quarters tiled with the frame range
written on each. Also prints, a quarter, the mean of each arm's difference panel over the top strip of the picture
(above the animals' heads: background only at these scenes), as a number beside the picture.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1644/swimmap1644.py [outdir]"""
import subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

P = "/home/smarton/fasth3/private/flash/firstlast-rung-shapes"
O = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1644/post/swim"
CELLS = {"fl10-768x1344": (768, 672, 0, 728, 2), "fl15-768x1344": (768, 672, 0, 728, 2), "fl10-1536x672": (1280, 280, 0, 336, 1), "fl15-1536x672": (1280, 280, 0, 336, 1)}
subprocess.run(["mkdir", "-p", O], check=True)
for cell, (w, h, x, y, cols) in CELLS.items():
    for seed in (44, 42, 43):
        f = f"{P}/{cell}-off-on.mp4" if seed == 44 else f"{P}/s{seed}/{cell}-off-on.mp4"
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", f, "-vf", f"crop={w}:{h}:{x}:{y}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        a = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
        n = len(a); q = [(1 + i * (n - 1) // 4, (i + 1) * (n - 1) // 4) for i in range(4)]
        tiles, nums = [], []
        for lo, hi in q:
            m = a[lo : hi + 1].astype(np.float32).mean(0)
            top = h // 6  # the top sixth of the picture: wall and shelves, no animal at these scenes
            nums.append((m[:top, : w // 2].mean(), m[:top, w // 2 :].mean()))
            im = Image.fromarray(np.clip(m * 3, 0, 255).astype(np.uint8))
            d = ImageDraw.Draw(im); d.text((6, 4), f"frames {lo}-{hi}  OFF", fill=255); d.text((w // 2 + 6, 4), f"frames {lo}-{hi}  ON", fill=255)
            tiles.append(im)
        rows = 4 // cols
        sheet = Image.new("L", (w * cols, h * rows))
        for i, im in enumerate(tiles):
            sheet.paste(im, ((i % cols) * w, (i // cols) * h))
        sheet.save(f"{O}/{cell}-s{seed}.png")
        print(f"SWIM {cell} s{seed} frames {n} top-strip mean of the difference panel, a quarter, OFF/ON: " + "  ".join(f"{o:.2f}/{k:.2f}" for o, k in nums))
print("SWIM1644 DONE")
