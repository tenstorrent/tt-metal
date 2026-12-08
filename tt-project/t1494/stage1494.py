#!/usr/bin/env python3
"""Task 1494, step 3: stage buckets of the frame-0 colour offset that can be read on CPU from files at hand.
(a) the start picture through the authors' VAE (task 1271's saved round trip of the hedgehog picture, a still);
(b) per fresh clip of task 1487: frame 0 as the device decoded it (lossless .yuv) and frame 0 of the raw export,
    both over the start picture.   Run: fasth3-cpu python -I stage1494.py OUT.json"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from read1494 import frames, luma, mag, picture_frame, uv  # noqa: E402

W, H = 1344, 768
D = "/home/smarton/fasth3/data/t1487"
C = "/home/smarton/fasth3/private/erosmax-colour/t1487/confirm"
TRIP = "/home/smarton/fasth3/private/stream-split/dip/vae/rows-vae-ex4-first.png"
CLIPS = (("F3 hedgehog s45", "ex4s45", "v1th-ex4s-10-f8-2p-s45", "ex4"), ("F1 face s44", "fa", "v1th-fas-10-f8-2p-s44", "fa"),
         ("F2 tracking s44", "mo", "v1th-mos-10-f8-2p-s44", "mo"))


def read(f, p):
    pu, pv, _, _ = uv(p, H, W)
    fu, fv, _, _ = uv(f, H, W)
    return {"colour": mag(f, H, W) / mag(p, H, W), "U": fu / pu, "V": fv / pv, "luma": luma(f, H, W) - luma(p, H, W)}


def line(tag, r):
    return f"{tag:44s} {r['colour']:.3f} | U {r['U']:.3f} V {r['V']:.3f} | luma {r['luma']:+.2f}"


def main(dst):
    out = {}
    p = picture_frame(f"{D}/frames/ex4-first.png", H, W)
    out["round trip hedgehog picture"] = r = read(picture_frame(TRIP, H, W), p)
    print(line("picture through the VAE (hedgehog, CPU)", r))
    for name, d, stem, pic in CLIPS:
        p = picture_frame(f"{D}/frames/{pic}-first.png", H, W)
        y = np.fromfile(f"{D}/out/v1th/{stem}.yuv", np.uint8, count=9 * H * 3 // 2 * W).reshape(9, H * 3 // 2, W)
        e = frames(f"{C}/{d}/clips/{stem}-a0.mp4", W, H, n=9)
        for tag, f in (("decoded frames", y), ("raw export", e)):
            out[f"{name} {tag}"] = rs = [read(f[k], p) for k in (0, 4, 8)]
            print(line(f"{name} {tag} frame 0", rs[0]), "| frames 4, 8:", " ".join(f"{x['colour']:.3f}" for x in rs[1:]))
    json.dump(out, open(dst, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
