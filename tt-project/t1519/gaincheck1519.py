"""gaincheck1519.py: is the key-on clip the key-off clip with one gain on U and V and nothing else?

Per seed pair of device frames (I420, lossless): luma bytes that differ; per frame the least-squares gain of
(U, V) - 128 of key on over key off; how far key on is from round(128 + g * (off - 128)) with the clip's one g.
Usage: gaincheck1519.py [root]   (root: /home/smarton/fasth3/data/t1519)
"""
import json, sys
from pathlib import Path

import numpy as np

H, W = 768, 1344
R = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1519") / "out" / "v1tp"


def load(tok):
    p = R / f"v1tp-ex2s-10-f8-{tok}.yuv"
    return np.memmap(p, np.uint8, "r").reshape(-1, H * 3 // 2, W) if p.exists() else None


rows = []
for seed in (42, 43, 44):
    off, on = load(f"po-s{seed}"), load(f"2p-s{seed}")
    if off is None or on is None:
        print(f"seed {seed}: a clip is missing; skipped")
        continue
    n = min(len(off), len(on))
    luma = sum(int(np.count_nonzero(off[i, :H] != on[i, :H])) for i in range(n))
    gs = []
    for i in range(n):
        a = off[i, H:].astype(np.float32) - 128.0
        b = on[i, H:].astype(np.float32) - 128.0
        gs.append(float((a * b).sum() / max(float((a * a).sum()), 1e-9)))
    g = float(np.median(gs))
    worst, far = 0, 0
    for i in range(n):
        want = np.rint(128.0 + g * (off[i, H:].astype(np.float32) - 128.0))
        d = np.abs(want - on[i, H:].astype(np.float32))
        worst = max(worst, int(d.max()))
        far += int(np.count_nonzero(d > 1))
    row = dict(seed=seed, frames=n, luma_bytes_differ=luma, gain_median=round(g, 5), gain_min=round(min(gs), 5),
               gain_max=round(max(gs), 5), max_code_off_one_gain=worst, chroma_bytes_over_1_code=far)
    rows.append(row)
    print("GAINCHECK", json.dumps(row))
print("GAINCHECK rows", len(rows))
