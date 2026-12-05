#!/usr/bin/env python3
"""Task 1339: the fur window (BOX=100,330,320,240 of 1344x768) as 2x crops, and where the subject sits in it.

  furcrops.py sheet OUT.jpg SEED LABEL=CLIP...   one row per clip: start picture, frames 8, 24, 120 (2x LANCZOS)
  furcrops.py offset CLIP...                     per clip and frame: the offset (dx, dy) at which the start
                                                 picture's fur window matches the frame best (blurred luma,
                                                 search +-64 px), the match there and at (0, 0), and the detail
                                                 share at (0, 0) and at that offset (perframe.py's own maths)
Reads only; start picture and Laplacian as /home/smarton/chat-run/perframe.py.
"""
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PIC = "/home/smarton/chat-run/chili/ex4-first.jpg"
W, H = 1344, 768
BX, BY, BW, BH = 100, 330, 320, 240
FRAMES = (8, 24, 120)
SEARCH = 64


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def grab(clip, fmt):
    """Frames 8, 24, 120 of a 1344x768 clip: rgb24 as decoded, or the stored Y plane."""
    sel = "select=" + "+".join("eq(n\\,%d)" % f for f in FRAMES)
    vf = sel + (",extractplanes=y" if fmt == "gray" else "")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", vf, "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", fmt, "-"], capture_output=True).stdout
    ch = 1 if fmt == "gray" else 3
    a = np.frombuffer(raw, np.uint8)
    assert len(a) == len(FRAMES) * W * H * ch, (clip, len(a))
    return a.reshape(len(FRAMES), H, W, ch) if ch == 3 else a.reshape(len(FRAMES), H, W)


def sheet(out, seed, pairs):
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    pic = cover(Image.open(PIC).convert("RGB"), W, H).crop((BX, BY, BX + BW, BY + BH))
    tw, th, bar = BW * 2, BH * 2, 30
    im = Image.new("RGB", (tw * (1 + len(FRAMES)), (th + bar) * len(pairs)), (0, 0, 0))
    for r, (label, clip) in enumerate(pairs):
        y = r * (th + bar)
        fr = grab(clip, "rgb24")
        tiles = [pic] + [Image.fromarray(fr[i]).crop((BX, BY, BX + BW, BY + BH)) for i in range(len(FRAMES))]
        names = ["start picture"] + ["frame %d" % f for f in FRAMES]
        for c, (t, n) in enumerate(zip(tiles, names)):
            im.paste(t.resize((tw, th), Image.LANCZOS), (c * tw, y + bar))
            strip = Image.new("RGB", (tw, bar), (0, 0, 0))  # a strip per tile: a long label cannot run into the next
            ImageDraw.Draw(strip).text((6, 4), "%s | s%s | %s" % (label, seed, n), fill=(255, 255, 0), font=font)
            im.paste(strip, (c * tw, y))
    im.save(out, quality=95)
    print("wrote %s %dx%d" % (out, im.width, im.height))


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (math.sqrt(float((a * a).sum()) * float((b * b).sum())) + 1e-9))


def offset(clips):
    rgb = np.asarray(cover(Image.open(PIC).convert("RGB"), W, H), dtype=np.float32)
    yp = 16 + (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 219 / 255
    ref = yp[BY:BY + BH, BX:BX + BW]
    lp, rb = lap(ref), blur(ref, 9)[::2, ::2]
    print("clip frame: dx dy (px) | match there, match at 0,0 | detail at 0,0, detail at the offset")
    for clip in clips:
        Y = grab(clip, "gray").astype(np.float32)
        for i, f in enumerate(FRAMES):
            fb = blur(Y[i], 9)
            best = (-2.0, 0, 0)
            for dy in range(-SEARCH, SEARCH + 1, 4):
                for dx in range(-SEARCH, SEARCH + 1, 4):
                    if BY + dy < 0 or BX + dx < 0 or BY + dy + BH > H or BX + dx + BW > W:
                        continue
                    v = ncc(rb, fb[BY + dy:BY + dy + BH:2, BX + dx:BX + dx + BW:2])
                    if v > best[0]:
                        best = (v, dx, dy)
            v0 = ncc(rb, fb[BY:BY + BH:2, BX:BX + BW:2])
            _, dx, dy = best
            d0 = lap(Y[i][BY:BY + BH, BX:BX + BW]) / lp
            d1 = lap(Y[i][BY + dy:BY + dy + BH, BX + dx:BX + dx + BW]) / lp
            print("%s f%d: %+d %+d | %.2f %.2f | %.2f %.2f" % (clip.split("/")[-1], f, dx, dy, best[0], v0, d0, d1))


if __name__ == "__main__":
    if sys.argv[1] == "sheet":
        sheet(sys.argv[2], sys.argv[3], [a.split("=", 1) for a in sys.argv[4:]])
    else:
        offset(sys.argv[2:])
