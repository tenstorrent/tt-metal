"""rows1297.py <a> <b> [<a> <b> ...]: one ROW line per pair of kept clips of tasks #1290 and #1297.

A clip is named by its path without the suffix (<clip>.yuv with <clip>.json beside it), or as `t1290:<label>/<name>`
or `t1297:<label>/<name>` under that task's out folder. Run it through tt-project/harness/bin/fasth3-cpu.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

DATA = Path("/home/smarton/fasth3/data")


def clip(name):
    task, _, rest = name.partition(":")
    stem = str(DATA / task / "out" / rest) if rest and task in ("t1290", "t1297") else name
    rec = json.loads(Path(stem + ".json").read_text())
    return rec, np.memmap(stem + ".yuv", dtype=rec["dtype"], mode="r").reshape(rec["shape"])


def row(a, b):
    (ra, fa), (rb, fb) = clip(a), clip(b)
    out = {"a": a, "b": b, "crc_a": ra["crc32"], "crc_b": rb["crc32"], "same_crc": ra["crc32"] == rb["crc32"]}
    if fa.shape != fb.shape:
        print("ROW " + json.dumps({**out, "shape_a": list(fa.shape), "shape_b": list(fb.shape)}))
        return
    n = sx = sy = sxx = syy = sxy = sse = 0.0
    worst = 0
    for x, y in zip(fa, fb):  # a frame at a time: the clips are not read whole
        x, y = x.astype(np.float64).ravel(), y.astype(np.float64).ravel()
        d = x - y
        n, sx, sy = n + x.size, sx + x.sum(), sy + y.sum()
        sxx, syy, sxy, sse = sxx + (x * x).sum(), syy + (y * y).sum(), sxy + (x * y).sum(), sse + (d * d).sum()
        worst = max(worst, int(np.abs(d).max()))
    mse = sse / n
    cov, vx, vy = sxy - sx * sy / n, sxx - sx * sx / n, syy - sy * sy / n
    out.update(psnr_db="inf" if mse == 0 else round(10 * math.log10(255.0**2 / mse), 2),
               pcc=round(cov / math.sqrt(vx * vy), 6) if vx > 0 and vy > 0 else None, max_abs_diff=worst)  # fmt: skip
    print("ROW " + json.dumps(out))


if __name__ == "__main__":
    args = sys.argv[1:]
    assert args and len(args) % 2 == 0, __doc__
    for a, b in zip(args[::2], args[1::2]):
        row(a, b)
