#!/usr/bin/env python3
"""Task 1325: the native-size hair window of both sharpened arms, one sheet a shape. CPU only, reads the clips, renders nothing.
Rows = seed x arm (one pass sharpened above two passes sharpened), columns = the start picture and frames 8, 24, last
(120, or 106 on 4 s clips), the window of task 1318's sheets (measure1318.HAIR) enlarged 1.5x. Output: O/crops/."""
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image

T = Path("/home/smarton/fasth3/tt-metal/tt-project")
_s = importlib.util.spec_from_file_location("measure1318", T / "t1318" / "measure1318.py")
q = importlib.util.module_from_spec(_s)
_s.loader.exec_module(q)  # no side effects on import; only CELLS, SEEDS, HAIR, label and the decode and tiles of measure1253
m = q.m
D18 = Path("/home/smarton/fasth3/data/t1318")  # read only
X18 = Path("/home/smarton/fasth3/private/two-pass-shapes/three-seeds")  # read only
O = Path("/home/smarton/fasth3/private/two-pass-shapes/three-seeds-same-export")

(O / "crops").mkdir(parents=True, exist_ok=True)
for cell, (sec, w, h, n) in q.CELLS.items():
    out = O / "crops" / f"{cell}-hair-same-export.png"
    if out.exists():
        continue
    at = [8, 24, min(120, n - 1)]
    x0, y0, s = q.HAIR[(w, h)]
    c = lambda a: a[y0 : y0 + s, x0 : x0 + s]  # noqa: E731
    P = np.asarray(Image.open(D18 / "frames" / f"ex4-first-{w}x{h}.png").convert("RGB"), np.uint8)
    rows = []
    for seed in q.SEEDS:
        for arm, mp4 in (
            ("one pass sharpened", X18 / "clips" / f"erosmax-{sec}s-{w}x{h}-one-pass-f6-sharp-s{seed}.mp4"),
            ("two passes sharpened", O / "clips" / f"erosmax-{sec}s-{w}x{h}-two-pass-f8-sharp-s{seed}.mp4"),
        ):
            f = dict(zip(at, m.decode(mp4, "rgb24", w, h, at)))
            rows.append([q.label(c(P), f"s{seed} {arm}: picture")] + [q.label(c(f[t]), f"f{t}") for t in at])
    tmp = O / "crops" / f"{cell}-hair-same-export.tmp.png"
    m.tiles(rows, 288, 288, tmp)
    tmp.replace(out)
    print("sheet", out.name, flush=True)
