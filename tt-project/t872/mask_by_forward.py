"""t872: density and per-chip load of #773's dumped 10 s masks, by forward (s0 = forward 1, the mask held mode froze).

CPU only. Reads /home/smarton/fasth3/data/t773/dump/time-243/mask_s<S>_l<L>.npy (10 layers x 8 forwards), each
[8 Q shards, 14 heads, 150 Q blocks, 150 key blocks] uint8 with one bit per key shard.
Prints, per forward: density over the layers, and how far the busiest Q shard (one chip of the ring) sits above the
mean shard. The op swaps row blocks across chips while the max is more than 1/32 above the mean
(sparse_ring_balance_plan.hpp, place_swaps).
"""
import glob
import re
import sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t773/dump/time-243"
files = sorted(glob.glob(D + "/mask_s*_l*.npy"))
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
out = {}
for f in files:
    s, l = map(int, re.search(r"mask_s(\d+)_l(\d+)", f).groups())
    kept = POP[np.load(f)]  # kept key blocks per byte, of 8
    out[(s, l)] = (kept.mean() / 8.0, kept.reshape(kept.shape[0], -1).sum(axis=1).astype(np.float64))
steps = sorted({s for s, _ in out})
layers = sorted({l for _, l in out})
print("files", len(files), "layers", layers)
for s in steps:
    dens = [out[(s, l)][0] for l in layers]
    over = [out[(s, l)][1].max() / out[(s, l)][1].mean() - 1.0 for l in layers]
    print(
        f"forward {s + 1}: density mean {np.mean(dens):.4f} min {np.min(dens):.4f} max {np.max(dens):.4f} | "
        f"busiest shard over mean shard: mean {np.mean(over):.3f} max {np.max(over):.3f}"
    )
d1 = np.mean([out[(steps[0], l)][0] for l in layers])
dr = np.mean([out[(s, l)][0] for s in steps[1:] for l in layers])
print(f"forward 1 density / mean of forwards 2..{len(steps)}: {d1 / dr:.4f}")
