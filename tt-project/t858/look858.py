#!/usr/bin/env python3
# t858 fl2v look (CPU only, blx04): the default clip beside the off-switch clip, and both beside the given first and
# last images. Per clip length it writes strip_f<frames>.png: given first image, five frames (first, quarter, middle,
# three quarters, last), given last image; top row defaults (fl2vdef), bottom row off switches (fl2voff). It also
# writes the default clip's first and last frame at full size beside the given image (ends_f<frames>.png), the
# quarter, middle and three-quarter frames at full size, defaults left and off right (mid_f<frames>.png), and
# prints each end frame's PSNR against the given image and the PSNR between the two clips.
# Usage: fasth3-cpu python -I look858.py [<data root, default /home/smarton/fasth3/data/t769>]   -> <root>/fl2v858/
import math, sys
from pathlib import Path

import cv2, numpy as np

R = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t769")
OUT = R / "fl2v858"
W, H = 1344, 768


def cover(path):  # as the driver's _cover_crop: scale to cover the canvas, then centre-crop
    img = cv2.imread(str(path))
    s = max(W / img.shape[1], H / img.shape[0])
    img = cv2.resize(img, (max(W, round(img.shape[1] * s)), max(H, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    y, x = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
    return img[y : y + H, x : x + W]


def frames(mp4):
    cap, out = cv2.VideoCapture(str(mp4)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse)


def small(f):
    return cv2.resize(f, (448, 256), interpolation=cv2.INTER_AREA)


OUT.mkdir(exist_ok=True)
first, last = cover(R / "cases/ex1_first.jpg"), cover(R / "cases/ex1_last.jpg")
for n in (243, 158):
    clips = {a: frames(R / f"out_{a}_f{n}/fl2v_ex1_s0.mp4") for a in ("fl2vdef", "fl2voff")}
    if not all(clips.values()):
        print(f"f{n}: missing clip(s): {[a for a, c in clips.items() if not c]}")
        continue
    d, o = clips["fl2vdef"], clips["fl2voff"]
    assert d[0].shape[:2] == (H, W), d[0].shape
    pick = [0, len(d) // 4, len(d) // 2, 3 * len(d) // 4, len(d) - 1]
    rows = [np.hstack([small(first)] + [small(c[min(i, len(c) - 1)]) for i in pick] + [small(last)]) for c in (d, o)]
    cv2.imwrite(str(OUT / f"strip_f{n}.png"), np.vstack(rows))
    cv2.imwrite(str(OUT / f"ends_f{n}.png"), np.vstack([np.hstack([first, d[0]]), np.hstack([last, d[-1]])]))
    cv2.imwrite(str(OUT / f"mid_f{n}.png"), np.vstack([np.hstack([d[i], o[min(i, len(o) - 1)]]) for i in pick[1:4]]))
    both = [psnr(x, y) for x, y in zip(d, o)]
    print(f"f{n}: frames {len(d)} / {len(o)} (defaults / off); end frames vs the given images, PSNR dB: "
          f"defaults first {psnr(d[0], first):.1f} last {psnr(d[-1], last):.1f}; off first {psnr(o[0], first):.1f} "
          f"last {psnr(o[-1], last):.1f}; defaults vs off: mean {np.mean(both):.1f} worst frame {np.min(both):.1f}; "
          f"{OUT}/strip_f{n}.png ends_f{n}.png")
