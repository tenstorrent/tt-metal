"""Task #1290: rows of the switch test's clips. python3 rows1290.py <label>/<clip> <label>/<clip> [...pairs].

Each pair: the two clips' crc32 from their .json records and, on the lossless yuv420p frames, PSNR (dB, 8 bit), PCC
and the largest difference. A clip is /home/smarton/fasth3/data/t1290/out/<label>/<clip>.yuv.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

OUT = Path("/home/smarton/fasth3/data/t1290/out")


def row(a, b):
    ra, rb = (json.loads((OUT / f"{x}.json").read_text()) for x in (a, b))
    rec = {"a": a, "b": b, "crc_a": ra["crc32"], "crc_b": rb["crc32"], "same_crc": ra["crc32"] == rb["crc32"]}
    if ra["shape"] != rb["shape"]:
        return rec | {"shapes": [ra["shape"], rb["shape"]]}
    fa, fb = (np.memmap(OUT / f"{x}.yuv", dtype=np.uint8, mode="r", shape=tuple(ra["shape"])) for x in (a, b))
    n = sse = sa = sb = saa = sbb = sab = 0.0
    peak = 0
    for i in range(fa.shape[0]):
        x, y = fa[i].astype(np.float64), fb[i].astype(np.float64)
        d = x - y
        n += x.size
        sse += float((d * d).sum())
        peak = max(peak, int(np.abs(d).max()))
        sa, sb = sa + float(x.sum()), sb + float(y.sum())
        saa, sbb, sab = saa + float((x * x).sum()), sbb + float((y * y).sum()), sab + float((x * y).sum())
    cov, va, vb = sab / n - sa * sb / n**2, saa / n - (sa / n) ** 2, sbb / n - (sb / n) ** 2
    psnr = "inf" if sse == 0 else round(10 * math.log10(255.0**2 / (sse / n)), 2)
    return rec | {"psnr_db": psnr, "pcc": round(cov / math.sqrt(va * vb), 6), "max_abs_diff": peak}


if __name__ == "__main__":
    args = sys.argv[1:]
    assert args and len(args) % 2 == 0, __doc__
    for a, b in zip(args[::2], args[1::2]):
        print("ROW " + json.dumps(row(a, b)), flush=True)
