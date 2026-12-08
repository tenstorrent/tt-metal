#!/usr/bin/env python3
"""Task 1497: is cycles per ns in the streaming profiler's ops CSV the chip clock?

Reads one ops CSV (a finished job's record; nothing runs on a device) and prints
- the rate (cycles per ns, in MHz) of every program row, by stretch of the capture;
- how many short rows sit on the 6.25 MHz grid the Blackhole PLL steps on;
- the rate along one forward (20 slices), mean over chips and for single chips.
usage: clock1497.py <ops.csv> <first op id of the forward> [programs a forward=1125]
"""
import sys
import numpy as np
import pandas as pd

csv, lo = sys.argv[1], int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1125
d = pd.read_csv(csv, usecols=[0, 1, 3, 4, 5, 6])
d.columns = ["dev", "g", "cores", "c0", "c1", "ns"]
d = d[d.ns > 0]
d["mhz"] = (d.c1 - d.c0) / d.ns * 1e3
print(f"rows {len(d)}, chips {d.dev.nunique()}, op ids {d.g.min()}-{d.g.max()}")


def pct(x):
    q = np.percentile(x, [0, 1, 10, 50, 90, 99, 100])
    return " ".join(f"{v:7.1f}" for v in q)


print("\nrate of single rows, MHz: min p1 p10 p50 p90 p99 max  (rows; ns-weighted mean)")
gmax = d.g.max()
edges = sorted(set([d.g.min(), lo - 3 * n, lo - n, lo, lo + n, lo + 2 * n, gmax + 1]))
edges = [e for e in edges if d.g.min() <= e <= gmax + 1]
for a, b in zip(edges[:-1], edges[1:]):
    s = d[(d.g >= a) & (d.g < b)]
    if len(s):
        w = (s.c1 - s.c0).sum() / s.ns.sum() * 1e3
        print(f"  op ids [{a}, {b}): {pct(s.mhz)}  ({len(s)}; {w:.1f})")

f = d[(d.g >= lo) & (d.g < lo + n)].copy()
print("\ngrid check: a row whose clock held one PLL step sits on a multiple of 6.25 MHz")
for name, s in (("forward rows under 0.5 ms", f[f.ns < 5e5]), ("forward rows 0.5-5 ms", f[(f.ns >= 5e5) & (f.ns < 5e6)]),
                ("forward rows over 5 ms", f[f.ns >= 5e6]), ("rows before the forward under 0.5 ms", d[(d.g < lo - 3 * n) & (d.ns < 5e5)])):
    if not len(s):
        continue
    off = np.abs((s.mhz / 6.25) - np.round(s.mhz / 6.25)) * 6.25
    print(f"  {name}: {len(s)} rows, within 0.1 MHz of the grid {np.mean(off < 0.1) * 100:.1f} % (chance 3.2 %), "
          f"within 0.5 MHz {np.mean(off < 0.5) * 100:.1f} % (chance 16 %)")
    top = (np.round(s.mhz / 6.25) * 6.25)[off < 0.1].value_counts().sort_index()
    if len(top):
        print("    grid steps held (MHz: rows): " + ", ".join(f"{k:.2f}: {v}" for k, v in top.items() if v >= max(3, len(s) // 200)))

print("\nrate along the forward, MHz (20 slices of its programs; ns-weighted): mean of chips | chip min | chip max")
f["slice"] = ((f.g - lo) * 20 // n).astype(int)
per = f.groupby(["slice", "dev"]).apply(lambda s: (s.c1 - s.c0).sum() / s.ns.sum() * 1e3)
t = per.unstack("dev")
for i, row in t.iterrows():
    print(f"  {i:2d}: {row.mean():7.1f} | {row.min():7.1f} | {row.max():7.1f}")
whole = f.groupby("dev").apply(lambda s: (s.c1 - s.c0).sum() / s.ns.sum() * 1e3)
print("\nforward, MHz by device id (rows of 8):")
v = whole.sort_index().values
for i in range(0, len(v), 8):
    print("  " + " ".join(f"{x:7.1f}" for x in v[i:i + 8]))
print(f"  mean {v.mean():.1f}, min {v.min():.1f}, max {v.max():.1f}")
print("\nlowest and highest single rows over 1 ms in the forward (MHz, device id, op id offset, ms):")
big = f[f.ns >= 1e6].sort_values("mhz")
for _, r in pd.concat([big.head(4), big.tail(4)]).iterrows():
    print(f"  {r.mhz:7.1f}  chip {int(r.dev):2d}  +{int(r.g - lo):4d}  {r.ns / 1e6:6.2f}")
