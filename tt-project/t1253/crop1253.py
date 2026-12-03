#!/usr/bin/env python
"""t1253: one square window of consecutive frames, both arms of a pair, enlarged (a look at move against shimmer).

  fasth3-cpu python -I crop1253.py <tag> <W> <H> <x0> <y0> <size> <first frame> <count>

Writes crops/<tag>-s44-run-<x0>-<y0>-f<first>.png: row 1 one pass, row 2 two-pass.
"""

import sys

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1253")
from measure1253 import X, decode, tiles  # noqa: E402

tag = sys.argv[1]
w, h, x0, y0, s, f0, n = (int(v) for v in sys.argv[2:9])
fr = list(range(f0, f0 + n))
rows = [
    [f[y0 : y0 + s, x0 : x0 + s] for f in decode(X / "clips" / f"{tag}-{a}-s44.mp4", "rgb24", w, h, fr)]
    for a in ("one-pass-f6", "two-pass-f8")
]
tiles(rows, 320, 320, X / "crops" / f"{tag}-s44-run-{x0}-{y0}-f{f0}.png")
