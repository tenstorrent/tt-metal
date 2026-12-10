#!/usr/bin/env python3
"""search.py GX GY [PIECES] : best NoC assignment found by random-restart local search for the 40 -> 8 fan-in, each run
cut into PIECES equal pieces (1 = whole runs). Compares with the op's greedy noc_choice. Host-only."""
import re, sys, collections, random
from types import SimpleNamespace

src = open(__file__.rsplit("/tools/", 1)[0] + "/fi_descriptor.py").read()
ns = {}
for fn in ("_noc_links", "noc_choice"):
    exec(re.search(rf"^def {fn}\(.*?(?=^def |\Z)", src, re.S | re.M).group(0), ns)
gx, gy = int(sys.argv[1]), int(sys.argv[2])
pieces = int(sys.argv[3]) if len(sys.argv) > 3 else 1
grid = SimpleNamespace(x=gx, y=gy)
srcs = [(j % 10, j // 10) for j in range(40)]
T = [(srcs[5 * k + i], (k, 0), 8192 // pieces) for k in range(8) for i in range(5) for _ in range(pieces)]
paths = [[ns["_noc_links"](s, d, n, grid) for n in (0, 1)] for s, d, _ in T]


def loads(nocs):
    L = collections.Counter()
    for (s, d, b), p, n in zip(T, paths, nocs):
        for l in p[n]:
            L[l] += b
    return L


def score(nocs):
    L = loads(nocs)
    return (max(L.values()), sum(v * v for v in L.values()))


g = ns["noc_choice"](T, grid)
print("greedy", score(g)[0])
best = None
rnd = random.Random(1)
for restart in range(60):
    nocs = [rnd.randint(0, 1) for _ in T]
    cur = score(nocs)
    improved = True
    while improved:
        improved = False
        for i in rnd.sample(range(len(T)), len(T)):
            nocs[i] ^= 1
            s = score(nocs)
            if s < cur:
                cur = s
                improved = True
            else:
                nocs[i] ^= 1
    if best is None or cur < best[0]:
        best = (cur, list(nocs))
print("search", best[0][0])
nocs = best[1]
for k in range(8):
    sel = [(T[j][0], nocs[j]) for j in range(len(T)) if T[j][1] == (k, 0)]
    print(f"target ({k},0):", " ".join(f"{s}:N{n}" for s, n in sel), " N1 share", sum(n for _, n in sel), "/", len(sel))
print("busiest:", loads(nocs).most_common(6))
