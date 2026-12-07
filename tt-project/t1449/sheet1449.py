#!/usr/bin/env python3
"""sheet1449.py: what the eye checks beside task #1449's chroma rows.

  sheet OUT.png FRAMES LABEL=CLIP.mp4 ...   a grid, one row per clip and one column per frame (FRAMES like 0,4,24),
                                            each cell at 1/3 size; LABEL=PICTURE.png gives the picture in every column
  gain A.yuv B.yuv FRAMES [OUT.png]         per frame: mean U - 128 and V - 128 of A and of B (frame minus a 16 px
                                            border), and the least-squares line B = gain x A + shift over the pixels
                                            of each plane; OUT.png: |chroma of B| - |chroma of A|, x16 around grey,
                                            one tile per frame (where on the frame B holds more chroma than A)
Raw frames are 1344x768 yuv420p (the driver's lossless files)."""

import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

W, H, M = 1344, 768, 8  # M: the 16 px border in chroma pixels


def grab(mp4, f):
    if mp4.endswith(".png"):
        return Image.open(mp4).convert("RGB").resize((W, H), Image.LANCZOS)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", mp4, "-vf", f"select='eq(n\\,{f})'", "-frames:v", "1", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout  # fmt: skip
    return Image.frombytes("RGB", (W, H), raw)


def sheet(out, frames, clips):
    cw, ch = W // 3, H // 3
    im = Image.new("RGB", (cw * len(frames), ch * len(clips)))
    d = ImageDraw.Draw(im)
    for r, item in enumerate(clips):
        label, path = item.split("=", 1)
        for c, f in enumerate(frames):
            im.paste(grab(path, f).resize((cw, ch), Image.LANCZOS), (c * cw, r * ch))
            d.rectangle((c * cw, r * ch, c * cw + 9 * len(label) + 60, r * ch + 14), fill=(0, 0, 0))
            d.text((c * cw + 3, r * ch + 2), f"{label} f{f}", fill=(255, 255, 255))
    im.save(out)


def planes(yuv, f):
    n = W * H * 3 // 2
    with open(yuv, "rb") as fh:
        fh.seek(n * f)
        a = np.frombuffer(fh.read(n), np.uint8).astype(np.float32)
    u = a[W * H : W * H * 5 // 4].reshape(H // 2, W // 2)[M:-M, M:-M] - 128
    v = a[W * H * 5 // 4 :].reshape(H // 2, W // 2)[M:-M, M:-M] - 128
    return u, v


def gain(a, b, frames, out=None):
    tiles = []
    for f in frames:
        (ua, va), (ub, vb) = planes(a, f), planes(b, f)
        row = [f"f{f:3d}"]
        for name, x, y in (("U", ua, ub), ("V", va, vb)):
            g, s = np.polyfit(x.ravel(), y.ravel(), 1)
            row.append(f"{name} mean {x.mean():6.2f} -> {y.mean():6.2f}  line {g:.3f} x + {s:5.2f}")
        ma, mb = np.hypot(ua, va), np.hypot(ub, vb)
        row.append(f"|chroma| {ma.mean():.2f} -> {mb.mean():.2f} ({mb.mean() / ma.mean():.3f})")
        print("  ".join(row))
        tiles.append(np.clip(128 + 16 * (mb - ma), 0, 255).astype(np.uint8))
    if out:
        Image.fromarray(np.concatenate(tiles, 1)).save(out)


if __name__ == "__main__":
    if sys.argv[1] == "sheet":
        sheet(sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4:])
    else:
        gain(sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")], *sys.argv[5:6])
