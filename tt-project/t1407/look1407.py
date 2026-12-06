#!/usr/bin/env python3
"""Task 1407: consecutive frames of a lossless .yuv clip (yuv420p 8 bit) at 2x beside their differences.

  look1407.py CLIP.yuv W H FIRST COUNT X,Y,CW,CH OUT.png

Top row: COUNT frames from FIRST, the crop at 2x (lanczos), each labelled with its index and the mean
absolute luma difference to the frame before over the whole frame. Bottom row: |frame - frame before| of the
crop, times 8, at 2x.
"""
import sys

import numpy as np
from PIL import Image, ImageDraw


def frame(mm, w, h, i):
    fs = w * h * 3 // 2
    b = np.asarray(mm[i * fs:(i + 1) * fs])
    y = b[:w * h].reshape(h, w)
    u = b[w * h:w * h + w * h // 4].reshape(h // 2, w // 2)
    v = b[w * h + w * h // 4:].reshape(h // 2, w // 2)
    return y, u, v


def rgb(y, u, v):
    h, w = y.shape
    im = Image.merge("YCbCr", (Image.fromarray(y), Image.fromarray(u).resize((w, h), Image.BILINEAR),
                               Image.fromarray(v).resize((w, h), Image.BILINEAR)))
    return im.convert("RGB")


def main():
    path, w, h, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    x, y0, cw, ch = (int(t) for t in sys.argv[6].split(","))
    out = sys.argv[7]
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    sheet = Image.new("RGB", (count * cw * 2, ch * 4), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    prev = frame(mm, w, h, first - 1)[0].astype(np.int16) if first > 0 else None
    for k in range(count):
        yy, u, v = frame(mm, w, h, first + k)
        im = rgb(yy, u, v).crop((x, y0, x + cw, y0 + ch)).resize((cw * 2, ch * 2), Image.LANCZOS)
        sheet.paste(im, (k * cw * 2, 0))
        cur = yy.astype(np.int16)
        if prev is not None:
            a = np.abs(cur - prev)
            d = float(a.mean())
            dm = np.clip(a[y0:y0 + ch, x:x + cw] * 8, 0, 255).astype(np.uint8)
            sheet.paste(Image.fromarray(dm).convert("RGB").resize((cw * 2, ch * 2), Image.NEAREST), (k * cw * 2, ch * 2))
            draw.text((k * cw * 2 + 6, 6), f"frame {first + k}  diff to {first + k - 1}: {d:.2f}", fill=(255, 255, 0))
            draw.text((k * cw * 2 + 6, ch * 2 + 6), f"|{first + k} - {first + k - 1}| x8", fill=(255, 255, 0))
        prev = cur
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
