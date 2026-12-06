#!/usr/bin/env python3
"""Task 1407: finding and cropping the alley face (CPU only; run with -I through harness/bin/fasth3-cpu).

  sheet OUT.png TILE_W COLS F label=CLIP.yuv ...        whole frames at frame F, scaled to TILE_W, a grid (to find a window)
  faces OUT.png F,F,... label=CLIP.yuv@X,Y,W,H ...      2x crops, one row a clip, each clip with its own window
                                                        (@X,Y,W,H;X,Y,W,H;... gives one window a frame; ZOOM=4 in the
                                                        environment gives 4x crops)
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw, ImageFont

from post1407 import FONT, H, W, yuv_rgb


def sheet(out, tw, cols, f, items):
    th = tw * H // W
    rows = (len(items) + cols - 1) // cols
    im = Image.new("RGB", (cols * tw, rows * (th + 18)), (20, 20, 20))
    dr = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 13)
    for i, it in enumerate(items):
        label, _, clip = it.partition("=")
        px, py = (i % cols) * tw, (i // cols) * (th + 18)
        dr.text((px + 2, py + 1), f"{label} f{f}", fill=(255, 255, 255), font=font)
        im.paste(yuv_rgb(clip, f).resize((tw, th), Image.LANCZOS), (px, py + 18))
    im.save(out)
    print("sheet", out, im.size)


def faces(out, frames, items):
    z = int(os.environ.get("ZOOM", "2"))
    font = ImageFont.truetype(FONT, 14)
    rows = []
    for it in items:
        label, _, rest = it.partition("=")
        clip, _, boxes = rest.partition("@")
        bs = [[int(v) for v in b.split(",")] for b in boxes.split(";")]
        if len(bs) == 1:
            bs = bs * len(frames)
        rows.append((label, clip, bs))
    cw = max(z * b[2] for _, _, bs in rows for b in bs) + 4
    ch = max(z * b[3] for _, _, bs in rows for b in bs) + 24
    im = Image.new("RGB", (len(frames) * cw + 4, len(rows) * ch + 4), (20, 20, 20))
    dr = ImageDraw.Draw(im)
    for r, (label, clip, bs) in enumerate(rows):
        for c, f in enumerate(frames):
            x, y, w, h = bs[c]
            px, py = 4 + c * cw, 4 + r * ch
            dr.text((px, py + 2), f"{label} f{f} ({x},{y},{w},{h})", fill=(255, 255, 255), font=font)
            im.paste(yuv_rgb(clip, f).crop((x, y, x + w, y + h)).resize((z * w, z * h), Image.LANCZOS), (px, py + 20))
    im.save(out)
    print("faces", out, im.size)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "sheet":
        sheet(a[1], int(a[2]), int(a[3]), int(a[4]), a[5:])
    elif a[0] == "faces":
        faces(a[1], [int(v) for v in a[2].split(",")], a[3:])
    else:
        sys.exit(__doc__)
