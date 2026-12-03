#!/usr/bin/env python3
"""plan.py GX GY : the NoC plan (noc_choice of fi_descriptor) of the 40 -> 8 fan-in (Qwen 2172 family) on a GX x GY
worker grid, host-only (no ttnn import): per target owner its runs (source core, NoC) and the busiest links."""
import re, sys, collections
from types import SimpleNamespace

src = open(__file__.rsplit("/tools/", 1)[0] + "/fi_descriptor.py").read()
ns = {}
for fn in ("_noc_links", "noc_choice"):
    m = re.search(rf"^def {fn}\(.*?(?=^def |\Z)", src, re.S | re.M)
    exec(m.group(0), ns)
gx, gy = int(sys.argv[1]), int(sys.argv[2])
grid = SimpleNamespace(x=gx, y=gy)
srcs = [(j % 10, j // 10) for j in range(40)]
transfers = [(srcs[5 * k + i], (k, 0), 8192) for k in range(8) for i in range(5)]
nocs = ns["noc_choice"](transfers, grid)
for k in range(8):
    print(f"target ({k},0):", " ".join(f"{transfers[5*k+i][0]}:N{nocs[5*k+i]}" for i in range(5)))
load = collections.Counter()
for (s, d, b), n in zip(transfers, nocs):
    for l in ns["_noc_links"](s, d, n, grid):
        load[l] += b
print("busiest:", load.most_common(8))
