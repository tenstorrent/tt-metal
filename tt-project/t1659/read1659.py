"""Task 1659: read a clip the way tt-project/t1524/host1524.py's `off` does, plus the framing rows of the 17:28 EST update.

  read1659.py <name>=<frames dir of PNGs | frames.yuv> [<name>=<...> ...] --out <dir> [--sheet 0,47,120,200,242]

off(frame) = mean over the frame less a 16 px border of Y - (G P + 16), divided by G (G = 219/255), P = BT.601 luma of the
cover-cropped first picture: full-range levels under the picture. For RGB frames Y = 16 + G luma601(frame), so
off = mean(inner(luma601(frame) - P)). PSNR rows: frame against the cover-cropped first and last pictures, on luma and on
RGB (a yuv clip is turned to RGB with the BT.601 limited-range matrix).
"""
import argparse
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

W, H, B = 1344, 768, 16
G = 219.0 / 255.0
EX = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4"
OFF_FRAMES = (0, 1, 2, 4, 8, 24, 120)
PSNR_FRAMES = (47, 120)


def luma(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def inner(a):
    return a[B:-B, B:-B]


def picture(name):
    img = Image.open("%s/%s.jpg" % (EX, name)).convert("RGB")
    s = max(W / img.width, H / img.height)
    nw, nh = max(W, math.ceil(img.width * s)), max(H, math.ceil(img.height * s))
    x, y = (nw - W) // 2, (nh - H) // 2
    return np.asarray(img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + W, y + H)), dtype=np.float64)


class Clip:
    def __init__(self, path):
        self.path = path
        if os.path.isdir(path):
            self.files = sorted(f for f in os.listdir(path) if f.endswith(".png"))
            self.n = len(self.files)
            self.yuv = None
        else:
            self.n = os.path.getsize(path) // (W * H * 3 // 2)
            self.yuv = np.memmap(path, dtype=np.uint8, mode="r", shape=(self.n, H * 3 // 2, W))

    def rgb(self, i):
        """Full-range RGB of frame i as float64 (H, W, 3)."""
        if self.yuv is None:
            a = np.asarray(Image.open(os.path.join(self.path, self.files[i])).convert("RGB"), dtype=np.float64)
            assert a.shape == (H, W, 3), a.shape
            return a
        f = self.yuv[i]
        y = (f[:H].astype(np.float64) - 16.0) / G
        u = f[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float64) - 128.0
        v = f[H + H // 4:].reshape(H // 2, W // 2).astype(np.float64) - 128.0
        u, v = (np.repeat(np.repeat(c, 2, 0), 2, 1) * (255.0 / 224.0) for c in (u, v))
        return np.clip(np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1), 0, 255)

    def luma(self, i):
        """Full-range BT.601 luma of frame i: straight from the stored Y for a yuv clip."""
        if self.yuv is None:
            return luma(self.rgb(i))
        return (self.yuv[i, :H].astype(np.float64) - 16.0) / G


def psnr(a, b):
    mse = float(np.mean((np.asarray(a, dtype=np.float64) - b) ** 2))
    return 99.0 if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default="0,47,120,200,242")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    first, last = picture("first"), picture("last")
    pf, pl = luma(first), luma(last)
    print("pictures (cover-cropped to %dx%d): mean luma less the border, first %.2f, last %.2f" % (
        W, H, inner(pf).mean(), inner(pl).mean()))
    clips = [(c.split("=", 1)[0], Clip(c.split("=", 1)[1])) for c in args.clips]
    for name, clip in clips:
        print("=== %s: %d frames, %s" % (name, clip.n, clip.path))
        frames = [i for i in OFF_FRAMES if i < clip.n] + [clip.n - 1]
        print("off (full-range levels under the first picture; the last frame also under the last picture):")
        for i in frames:
            y = clip.luma(i)
            extra = "   under the last picture %+.2f" % float(inner(y - pl).mean()) if i == clip.n - 1 else ""
            print("  frame %3d: mean luma %7.2f  off %+7.2f%s" % (i, inner(y).mean(), float(inner(y - pf).mean()), extra))
        print("PSNR against the first / last picture (luma dB, RGB dB); * marks the nearer picture:")
        for i in [i for i in PSNR_FRAMES if i < clip.n]:
            y, rgb = clip.luma(i), clip.rgb(i)
            a = (psnr(y, pf), psnr(rgb, first))
            b = (psnr(y, pl), psnr(rgb, last))
            print("  frame %3d: first luma %.2f RGB %.2f%s | last luma %.2f RGB %.2f%s" % (
                i, a[0], a[1], " *" if a[1] >= b[1] else "", b[0], b[1], " *" if b[1] > a[1] else ""))
        curve = [float(inner(clip.luma(i)).mean()) for i in range(0, clip.n, 8)]
        print("mean luma every 8th frame: " + " ".join("%.0f" % v for v in curve))
    # the sheet: one row per clip, the pictures at the two ends of a top row
    want = [int(x) for x in args.sheet.split(",")]
    tw, th, pad = 448, 256, 18
    rows = [("pictures", None)] + clips
    sheet = Image.new("RGB", (tw * len(want), (th + pad) * len(rows)), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for r, (name, clip) in enumerate(rows):
        for c, i in enumerate(want):
            if clip is None:
                if c not in (0, len(want) - 1):
                    continue
                a, label = (first, "first picture") if c == 0 else (last, "last picture")
            else:
                j = min(i, clip.n - 1)
                a, label = clip.rgb(j), "%s frame %d%s" % (name, j, "" if j == i else " (its last)")
            im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((tw, th), Image.LANCZOS)
            sheet.paste(im, (c * tw, r * (th + pad) + pad))
            draw.text((c * tw + 4, r * (th + pad) + 3), label, fill=(255, 255, 255))
    path = os.path.join(args.out, "sheet-%s.png" % "-".join(n for n, _ in clips))
    sheet.save(path)
    print("sheet: %s" % path)


if __name__ == "__main__":
    sys.exit(main())
