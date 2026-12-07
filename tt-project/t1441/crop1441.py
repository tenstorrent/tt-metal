#!/usr/bin/env python3
"""crop1441.py: task 1441's close looks for the Euler recheck (1344x768 yuv420p clips, read only).
  crop OUT.png PICTURE.png X,Y,W,H SCALE F,F,... TAG=PATH.yuv ...   one row a clip: the window of the picture (the
       start picture, or the last picture for a last-frame look), then of each named frame, SCALE times the size;
       enlarged with no smoothing (nearest), so a ring or a halo stays what it is.
  diff OUT.png F,F,... TAG=PATH.yuv ...   one row a clip: the diff picture (|frame - frame before| x 8, as the diff
       videos show it) at each named frame, then at the frame of the largest whole-frame change with the two colour
       frames around it, all at quarter size. Prints one line a clip: the frame and size of that largest change."""
import os
import sys
import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
FS = W * H * 3 // 2


def raw(path, i):
    with open(path, "rb") as f:
        f.seek(FS * i)
        return np.frombuffer(f.read(FS), np.uint8)


def rgb(path, i):
    b = raw(path, i)
    y = b[:W * H].reshape(H, W).astype(np.float32)
    u = b[W * H:W * H * 5 // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    v = b[W * H * 5 // 4:].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    y = (y - 16) * 255 / 219
    r, g, bl = y + 1.5748 * v * 255 / 224, y - (0.1873 * u + 0.4681 * v) * 255 / 224, y + 1.8556 * u * 255 / 224
    return np.clip(np.stack([r, g, bl], -1), 0, 255).astype(np.uint8)


def luma(path, i):
    return raw(path, i)[:W * H].reshape(H, W).astype(np.int16)


def sheet(rows, tw, th, out):
    n = max(len(r) for r in rows)
    im = Image.new("RGB", (tw * n, (th + 14) * len(rows)))
    d = ImageDraw.Draw(im)
    for r, cells in enumerate(rows):
        for c, (label, pic) in enumerate(cells):
            im.paste(pic, (c * tw, r * (th + 14) + 14))
            d.text((c * tw + 3, r * (th + 14) + 2), label, fill=(255, 255, 0))
    im.save(out)


def crop(a):
    out, pic, (x, y, w, h), k = a[0], Image.open(a[1]).convert("RGB").resize((W, H), Image.LANCZOS), [int(v) for v in a[2].split(",")], float(a[3])
    frames, clips = [int(f) for f in a[4].split(",")], [c.split("=", 1) for c in a[5:]]
    tw, th, name = int(w * k), int(h * k), os.path.splitext(os.path.basename(a[1]))[0] + " (picture)"
    cut = lambda p: p.crop((x, y, x + w, y + h)).resize((tw, th), Image.NEAREST if k >= 1 else Image.LANCZOS)
    rows = [[(name, cut(pic))] + [("%s f%d" % (t, f), cut(Image.fromarray(rgb(p, f)))) for f in frames] for t, p in clips]
    sheet(rows, tw, th, out)


def diff(a):
    out, frames, clips = a[0], [int(f) for f in a[1].split(",")], [c.split("=", 1) for c in a[2:]]
    tw, th = W // 4, H // 4
    small = lambda arr: Image.fromarray(arr).convert("RGB").resize((tw, th), Image.LANCZOS)
    dpic = lambda p, f: small(np.clip(np.abs(rgb(p, f).astype(np.int16) - rgb(p, f - 1).astype(np.int16)) * 8, 0, 255).astype(np.uint8))
    rows = []
    for t, p in clips:
        n = os.path.getsize(p) // FS
        prev, d = luma(p, 0), [0.0]
        for i in range(1, n):
            cur = luma(p, i)
            d.append(float(np.abs(cur - prev).mean()))
            prev = cur
        pk = int(np.argmax(d))
        print("%s largest whole-frame luma change %.2f at frame %d (median %.2f)" % (t, d[pk], pk, float(np.median(d[1:]))))
        cells = [("%s diff f%d" % (t, f), dpic(p, f)) for f in frames if 0 < f < n]
        cells += [("peak f%d d=%.1f: before" % (pk, d[pk]), small(rgb(p, pk - 1))), ("frame %d" % pk, small(rgb(p, pk))), ("diff", dpic(p, pk))]
        rows.append(cells)
    sheet(rows, tw, th, out)


if __name__ == "__main__":
    {"crop": crop, "diff": diff}[sys.argv[1]](sys.argv[2:])
