#!/usr/bin/env python
"""t1565: (a) does the export's band hold read the tip trim's 4x4 ordered dither through its stride-2 samples?
The s44 10 s 1344x768 clip's first frames: tip trim, then the server's pinned export with the band hold's sample
stride as served (2) and at 1; and the trimmed frame's mean Cb, Cr against the picture over all chroma pixels and
over the [::2, ::2] samples. (b) a crops sheet of a changed square cell (off, old trim, new trim). CPU only.

  check1565.py OUT.json SHEET.png
"""
import json
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1565")
import recompute1565 as r

D20, D82 = "/home/smarton/fasth3/data/t1520", "/home/smarton/fasth3/data/t1482"
old, new, server = r.tree_trim(r.OLD), r.tree_trim(r.NEW), r.server_export()
out = {}

# (a)
w, h, n = 1344, 768, 40
image = Image.open(f"{D20}/frames/ex4-first-1344x768.png").convert("RGB")
picture = np.asarray(image)
base = new._picture_magnitude(picture)
off = np.fromfile(f"{D82}/out/v1th/v1th-ex4s-10-f8-2r-s44.yuv", np.uint8, n * h * 3 // 2 * w).reshape(n, h * 3 // 2, w)
trim = off.copy()
new.ChromaRampTrim(h, None, lambda line: None, picture)(trim)
ref = server._match_planes(*np.split(server._yuv420p_frame(image), [h]), h) if False else None
ref_frame = server._yuv420p_frame(image)
ref_c = ref_frame[h:].reshape(2, h // 2, -1).astype(np.float32) - 128


def exported(frames, stride):
    server.TONE_MATCH_STRIDE = stride
    frames = frames.copy()
    hold = server.ToneHold(image, server.TONE_HOLD_FRAMES, match=True)
    for i in range(n):
        hold(frames[i:i + 1])
    band = np.round(hold._band, 2).tolist()
    frames = server.pin_first_frame(frames, image)
    return [round(new._magnitude(frames[t], h) / base, 4) for t in (0, 8, 24, n - 1)], band


for label, frames in (("off", off), ("new", trim)):
    out[f"{label} alone"] = [round(new._magnitude(frames[t], h) / base, 4) for t in (0, 8, 24, n - 1)]
    for stride in (2, 1):
        rows, band = exported(frames, stride)
        out[f"{label}+exp stride {stride}"] = rows
        out[f"{label}+exp stride {stride} band Cb,Cr"] = band[1:]
    for t in (8, 24):
        c = frames[t][h:].reshape(2, h // 2, -1).astype(np.float32) - 128 - ref_c
        out[f"{label} frame {t} mean Cb,Cr minus picture: all, [::2,::2], [1::2,1::2]"] = [
            np.round(c.mean((1, 2)), 3).tolist(), np.round(c[:, ::2, ::2].mean((1, 2)), 3).tolist(),
            np.round(c[:, 1::2, 1::2].mean((1, 2)), 3).tolist()]
for key, value in out.items():
    print(key, value, flush=True)

# (b) 8 s 768x768 seed 44: the pair with the largest move between the two trims
w, h = 768, 768
image = Image.open(f"{D20}/frames/ex4-first-768x768.png").convert("RGB")
picture = np.asarray(image)
base = new._picture_magnitude(picture)
off = np.fromfile(f"{D20}/out/v1t/v1t-ex4s-8-768x768-f8-2o-s44.yuv", np.uint8, 121 * h * 3 // 2 * w).reshape(121, h * 3 // 2, w)
arms, curves = {"off": off}, {}
for label, module in (("old", old), ("new", new)):
    arms[label] = off.copy()
    module.ChromaRampTrim(h, None, lambda line: None, picture)(arms[label])
for label, frames in arms.items():
    curves[label] = [new._magnitude(frame, h) / base for frame in frames]
    out[f"square 8 s s44 {label}"] = [round(curves[label][t], 4) for t in (0, 8, 24, 120)]
    print(label, out[f"square 8 s s44 {label}"], flush=True)
r.sheet(sys.argv[2], picture, arms, [8, 24, 120], h, curves, base)
json.dump(out, open(sys.argv[1], "w"), indent=1)
