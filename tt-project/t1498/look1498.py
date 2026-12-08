#!/usr/bin/env python3
"""look1498.py BASE.yuv ARM.yuv OUTDIR GAIN BASE_LABEL ARM_LABEL      (python -I; called by post1498.sh)

Task 1498, for the eye, from the lossless frames (yuv420p 1344x768, TV range, BT.601), no model:
  OUTDIR/fur-2x-f8-24-120.png            2x pixel-doubled crops of the fur window BOX=100,330,320,240 (RULE-add-1498.txt)
                                         at frames 8, 24, 120: one line a frame, base left, arm right (three 2x crops in
                                         one row would be 1920 px wide; the sheet stays under 1600)
  OUTDIR/diff-x<GAIN>-f8-24-120-240.png  |arm - base| of the luma x GAIN at frames 8, 24, 120, 240, each frame at half
                                         size (2x2 maximum, so a lone pixel stays), 2 x 2 on one sheet
Prints one line a file and the mean and largest luma difference of each frame shown.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1344, 768
FS = W * H * 3 // 2
BOX = (100, 330, 320, 240)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(n):
    try:
        return ImageFont.truetype(FONT, n)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def planes(mm, i):
    o = i * FS
    y = np.asarray(mm[o:o + W * H]).reshape(H, W)
    u = np.asarray(mm[o + W * H:o + W * H * 5 // 4]).reshape(H // 2, W // 2)
    v = np.asarray(mm[o + W * H * 5 // 4:o + FS]).reshape(H // 2, W // 2)
    return y, u, v


def rgb(mm, i):
    y, u, v = planes(mm, i)
    y = (y.astype(np.float32) - 16) * (255 / 219)
    u = np.repeat(np.repeat(u, 2, 0), 2, 1).astype(np.float32) - 128
    v = np.repeat(np.repeat(v, 2, 0), 2, 1).astype(np.float32) - 128
    k = 255 / 224
    out = np.stack([y + 1.402 * k * v, y - 0.344136 * k * u - 0.714136 * k * v, y + 1.772 * k * u], -1)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def main(base, arm, outdir, gain, bl, al):
    a, b = np.memmap(base, np.uint8, "r"), np.memmap(arm, np.uint8, "r")
    if a.size != b.size or a.size % FS or not a.size:
        sys.exit(f"frame files differ in size or are not whole {W}x{H} frames ({a.size} and {b.size} bytes)")
    n, out, g = a.size // FS, Path(outdir), float(gain)
    out.mkdir(parents=True, exist_ok=True)
    x, y, w, h = BOX
    fr = [min(f, n - 1) for f in (8, 24, 120)]
    pad, top = 8, 34
    sheet = Image.new("RGB", (2 * (2 * w) + 3 * pad, len(fr) * (2 * h + top) + pad), "black")
    dr = ImageDraw.Draw(sheet)
    for r, f in enumerate(fr):
        for c, (mm, lab) in enumerate(((a, f"base {bl}"), (b, f"arm {al}"))):
            crop = Image.fromarray(rgb(mm, f)[y:y + h, x:x + w]).resize((2 * w, 2 * h), Image.NEAREST)
            px, py = pad + c * (2 * w + pad), r * (2 * h + top) + top
            sheet.paste(crop, (px, py))
            dr.text((px + 4, py - top + 6), f"{lab}  frame {f}  window {x},{y},{w},{h}  2x", fill="white", font=font(20))
    p1 = out / "fur-2x-f8-24-120.png"
    sheet.save(p1)
    print(f"{p1}  ({sheet.width}x{sheet.height}; lines = frames 8, 24, 120; left base {bl}, right arm {al})")

    fr = [min(f, n - 1) for f in (8, 24, 120, 240)]
    hw, hh = W // 2, H // 2
    sheet = Image.new("L", (2 * hw + 3 * pad, 2 * (hh + top) + pad), 0)
    dr = ImageDraw.Draw(sheet)
    stats = []
    for i, f in enumerate(fr):
        d = np.abs(planes(b, f)[0].astype(np.int16) - planes(a, f)[0].astype(np.int16))
        stats.append(f"f{f} mean {d.mean():.3f} max {int(d.max())}")
        half = d.reshape(hh, 2, hw, 2).max(axis=(1, 3))
        px, py = pad + (i % 2) * (hw + pad), (i // 2) * (hh + top) + top
        sheet.paste(Image.fromarray(np.clip(half * g, 0, 255).astype(np.uint8)), (px, py))
        dr.text((px + 4, py - top + 6), f"|arm - base| luma x{gain}  frame {f}  mean {d.mean():.2f} max {int(d.max())} grey levels", fill=255, font=font(20))
    p2 = out / f"diff-x{gain}-f8-24-120-240.png"
    sheet.save(p2)
    print(f"{p2}  ({sheet.width}x{sheet.height}; half size, 2x2 maximum)")
    print("  |arm - base| luma, grey levels: " + "; ".join(stats))


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    main(*sys.argv[1:7])
