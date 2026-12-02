#!/usr/bin/env python
"""sheet1157.py LOOK_DIR OUT_DIR: the text scene (c4, seed 42, 448x256, 107 frames) of task 1157 in pixels.

Reads the lossless encodes look1124.py wrote into LOOK_DIR (R2-c4 = ComfyUI's own run, v1t.rb-* = blx04 job 168 with
the four speed settings off, v1t.r-* = blx04 job 141 with them on; arm c = fed the reference's start and step noise,
l = own step noise, e = Euler) and writes into OUT_DIR
  sheet-R2-c4.png        frames 0, 24, 53, 106 down; reference | four off arm c | four on arm c across (2x)
  sheet-R2-c4-arms.png   the same frames; reference | four off c | four off l | four off e | four on l | four on e (1x)
and prints, per twin against the reference: luma PSNR and PCC per frame (mean, lowest, frames 0, 24, 53, 106), the
same on 8x8 block means (the layout without the fine detail), the mean of |frame n+1 - frame n| of the luma, the
mean R, G, B.
Run with -I from a folder that holds no downloaded tree.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H, N = 448, 256, 107
FRAMES = (0, 24, 53, 106)
look, out = Path(sys.argv[1]), Path(sys.argv[2])
REF = "R2-c4"
TWINS = [(f"v1t.{lab}-c4r-r-f8-{arm}-s42", f"four {state}, arm {arm}")
         for lab, state in (("rb", "off"), ("r", "on")) for arm in "cle"]


def rgb(name):
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-i", str(look / f"{name}.lossless.mkv"), "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(N, H, W, 3)


def luma(a):
    a = a.astype(np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def pcc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def psnr(a, b):
    return float(10 * np.log10(255.0 ** 2 / ((a - b) ** 2).mean()))


def blocks(y):
    return y.reshape(y.shape[0], H // 8, 8, W // 8, 8).mean((2, 4))


def row(tag, vals):
    v = np.array(vals)
    at = " ".join(f"f{f} {v[f]:.3f}" if v[f] < 2 else f"f{f} {v[f]:.1f}" for f in FRAMES)
    fmt = "{:.3f}" if v.max() < 2 else "{:.1f}"
    return f"    {tag}: mean {fmt.format(v.mean())}, lowest {fmt.format(v.min())} (frame {int(v.argmin())}); {at}"


clips = {REF: rgb(REF)}
for name, _ in TWINS:
    clips[name] = rgb(name)
ys = {k: luma(v) for k, v in clips.items()}
print(f"text scene c4 seed 42, {W}x{H}, {N} frames; lossless frames; luma = 0.299 R + 0.587 G + 0.114 B")
r = ys[REF]
print(f"{REF} (ComfyUI's own run): mean R G B {clips[REF].mean((0, 1, 2)).round(1).tolist()}, "
      f"mean |frame n+1 - frame n| of the luma {np.abs(np.diff(r, axis=0)).mean():.2f}")
for name, what in TWINS:
    y = ys[name]
    print(f"{name} ({what}) against {REF}:")
    print(row("luma PSNR dB per frame", [psnr(r[i], y[i]) for i in range(N)]))
    print(row("luma PCC per frame", [pcc(r[i], y[i]) for i in range(N)]))
    rb, yb = blocks(r), blocks(y)
    print(row("8x8 block means, PCC per frame", [pcc(rb[i], yb[i]) for i in range(N)]))
    print(f"    mean R G B {clips[name].mean((0, 1, 2)).round(1).tolist()}, "
          f"mean |frame n+1 - frame n| of the luma {np.abs(np.diff(y, axis=0)).mean():.2f}")
a, b = ys["v1t.rb-c4r-r-f8-c-s42"], ys["v1t.r-c4r-r-f8-c-s42"]
print("four off arm c against four on arm c (device against device, same noise):")
print(row("luma PSNR dB per frame", [psnr(a[i], b[i]) for i in range(N)]))
print(row("luma PCC per frame", [pcc(a[i], b[i]) for i in range(N)]))


def sheet(path, cols, zoom):
    pad = 18
    im = Image.new("RGB", (len(cols) * W * zoom, len(FRAMES) * (H * zoom + pad)), "black")
    d = ImageDraw.Draw(im)
    for j, f in enumerate(FRAMES):
        for i, (name, label) in enumerate(cols):
            tile = Image.fromarray(clips[name][f]).resize((W * zoom, H * zoom), Image.NEAREST)
            im.paste(tile, (i * W * zoom, j * (H * zoom + pad) + pad))
            d.text((i * W * zoom + 4, j * (H * zoom + pad) + 3), f"{label}, frame {f}", fill="white")
    im.save(path)
    print(f"wrote {path} {im.size[0]}x{im.size[1]}")


out.mkdir(parents=True, exist_ok=True)
sheet(out / "sheet-R2-c4.png", [(REF, "ComfyUI"), ("v1t.rb-c4r-r-f8-c-s42", "device four off, arm c (job 168)"),
                                ("v1t.r-c4r-r-f8-c-s42", "device four on, arm c (job 141)")], 2)
sheet(out / "sheet-R2-c4-arms.png", [(REF, "ComfyUI")] + [(n, f"device {w}") for n, w in TWINS if "-c-" not in n or ".rb-" in n], 1)
