#!/usr/bin/env python3
"""t1200: stills of the authors' CPU clip beside the two device twins (448x256, 22 frames, one start noise).
Run with -I, through fasth3-cpu.

  twsheet1200.py --out DIR --ref REFDIR --twm NAME.yuv --two NAME.yuv

Reads the authors' lossless frames (REFDIR/frames/NNNN.png) and the twins' raw yuv420 clips. Writes
DIR/tcrop/read/tw-sheet-authors.jpg: one line a frame (0, 7, 14, 21), columns authors' | main | ours | |main - authors'| x4
| |ours - authors'| x4, and DIR/read/tw-stills.txt: PSNR of each twin against the authors' frame, every frame (RULE.txt
section 7: listed only, decides nothing). Opens pictures only; no time is read or written.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H, N = 448, 256, 22
ROWS = [0, 7, 14, 21]


def yuv(path):
    """RGB frames of a raw yuv420p clip. The export writes BT.601 limited range (models/tt_dit/utils/yuv_d2h.py:93)."""
    raw = np.fromfile(path, np.uint8)
    size = W * H * 3 // 2
    assert raw.size == size * N, (path, raw.size)
    out = []
    for i in range(N):
        f = raw[i * size : (i + 1) * size]
        y = (f[: W * H].reshape(H, W).astype(np.float32) - 16.0) * (255.0 / 219.0)
        u = f[W * H : W * H * 5 // 4].reshape(H // 2, W // 2)
        v = f[W * H * 5 // 4 :].reshape(H // 2, W // 2)
        cb, cr = ((np.asarray(Image.fromarray(c).resize((W, H), Image.BILINEAR), np.float32) - 128.0) * (255.0 / 224.0) for c in (u, v))
        rgb = np.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], -1)
        out.append(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))
    return np.stack(out)


def tag(a, text):
    im = Image.fromarray(a.copy())
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 7 * len(text) + 8, 14), fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return np.asarray(im)


def psnr(a, b):
    e = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if e == 0 else float(10 * np.log10(255.0**2 / e))


def main():
    ap = argparse.ArgumentParser()
    for name in ("out", "ref", "twm", "two"):
        ap.add_argument("--" + name, required=True)
    args = ap.parse_args()
    out = Path(args.out)
    frames = sorted((Path(args.ref) / "frames").glob("*.png"))
    assert len(frames) == N, len(frames)
    au = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in frames])
    assert au.shape == (N, H, W, 3), au.shape
    legs = {"main (job 468)": yuv(args.twm), "ours, all off (job 475)": yuv(args.two)}
    lines = []
    for i in ROWS:
        cells = [tag(au[i], f"authors' code, CPU f{i}")]
        cells += [tag(a[i], f"{label} f{i}") for label, a in legs.items()]
        for label, a in legs.items():
            d = np.clip(np.abs(a[i].astype(np.int16) - au[i].astype(np.int16)) * 4, 0, 255).astype(np.uint8)
            cells.append(tag(d, f"|{label.split(' ')[0].rstrip(',')} - authors'| x4"))
        lines.append(np.concatenate(cells, axis=1))
    sheet = np.concatenate(lines, axis=0)
    p = out / "tcrop" / "read" / "tw-sheet-authors.jpg"
    Image.fromarray(sheet).save(p, quality=92)
    text = [f"Stills: the authors' code on CPU against the two device twins, 448x256, 22 frames, one start noise. Sheet: {p}",
            "The twins' pictures passed through yuv420 (their export, BT.601 limited range, converted back here); the authors' frames are lossless. PSNR is listed only (RULE.txt section 7).",
            "frame   main (job 468)   ours, all off (job 475)   main against ours"]
    m, o = legs.values()
    for i in range(N):
        text.append(f"{i:5d}   {psnr(m[i], au[i]):14.1f}   {psnr(o[i], au[i]):23.1f}   {psnr(m[i], o[i]):17.1f}")
    text.append(f"median  {np.median([psnr(m[i], au[i]) for i in range(N)]):14.1f}   {np.median([psnr(o[i], au[i]) for i in range(N)]):23.1f}   {np.median([psnr(m[i], o[i]) for i in range(N)]):17.1f}")
    (out / "read" / "tw-stills.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
