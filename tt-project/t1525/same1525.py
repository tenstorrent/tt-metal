#!/usr/bin/env python3
"""same1525.py <label> <a.yuv> <b.yuv> ...   (triples; raw I420 1344x768)
Do two renders differ at all? Per pair: byte-equal or not, frames whose luma differs, mean and max absolute luma
difference over the clip and in frame 0, 120 and 242. CPU only, one frame at a time."""
import os
import sys

import numpy as np

W, H = 1344, 768
FS = W * H * 3 // 2
a = sys.argv[1:]
print(f"{'pair':12} {'bytes':>9} {'frames':>6} {'luma differs in':>15} {'mean |dY|':>9} {'max |dY|':>8} {'f0':>6} {'f120':>6} {'f242':>6}")
for i in range(0, len(a) - 2, 3):
    lab, pa, pb = a[i : i + 3]
    if not (os.path.exists(pa) and os.path.exists(pb)):
        print(f"{lab:12} missing")
        continue
    n = min(os.path.getsize(pa), os.path.getsize(pb)) // FS
    same_bytes = os.path.getsize(pa) == os.path.getsize(pb)
    nd, tot, mx, at = 0, 0.0, 0, {}
    with open(pa, "rb") as fa, open(pb, "rb") as fb:
        for f in range(n):
            ba, bb = fa.read(FS), fb.read(FS)
            if ba != bb:
                same_bytes = False
            ya = np.frombuffer(ba, np.uint8, W * H).astype(np.int16)
            yb = np.frombuffer(bb, np.uint8, W * H).astype(np.int16)
            d = np.abs(ya - yb)
            m = float(d.mean())
            nd += int(m > 0)
            tot += m
            mx = max(mx, int(d.max()))
            if f in (0, 120, 242):
                at[f] = m
    print(f"{lab:12} {'equal' if same_bytes else 'differ':>9} {n:6d} {nd:15d} {tot / max(n, 1):9.3f} {mx:8d} " + " ".join(f"{at.get(f, float('nan')):6.2f}" for f in (0, 120, 242)))
