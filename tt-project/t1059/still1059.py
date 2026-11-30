#!/usr/bin/env python3
"""still1059.py CLIP OUT.png [FRAME]: frame 100 of a clip with a 100 px grid and its coordinates, to place the fur and
shelf-edge windows by eye before any measure of the clip is read. OUT.png.plain.png is the same frame without the grid."""
import subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

clip, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", clip], capture_output=True, text=True)
w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", "select=eq(n\\,%d)" % n, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True).stdout
im = Image.fromarray(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)[0])
im.save(out + ".plain.png")
d = ImageDraw.Draw(im)
for x in range(0, w, 100):
    d.line([x, 0, x, h], fill=(255, 255, 0) if x % 500 == 0 else (255, 255, 255), width=1)
    d.rectangle([x + 1, 0, x + 28, 11], fill=(0, 0, 0)); d.text((x + 2, 0), str(x), fill=(255, 255, 0))
for y in range(0, h, 100):
    d.line([0, y, w, y], fill=(255, 255, 0) if y % 500 == 0 else (255, 255, 255), width=1)
    d.rectangle([0, y + 1, 26, y + 12], fill=(0, 0, 0)); d.text((1, y + 1), str(y), fill=(255, 255, 0))
im.save(out)
print(out, w, h)
