#!/usr/bin/env python3
"""rules.py : evaluates in-kernel NoC choice rules against the link-load model of linkload.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from linkload import NX, NY, best, load, report, transfers  # noqa: E402


def hops(s, d, noc):
    (sx, sy), (tx, ty) = s, d
    if noc == 0:
        return (tx - sx) % NX + (ty - sy) % NY
    return (sy - ty) % NY + (sx - tx) % NX


RULES = {
    "shortest (tie NoC0)": lambda s, d: 0 if hops(s, d, 0) <= hops(s, d, 1) else 1,
    "x-leg no wrap: sx<=tx NoC0": lambda s, d: 0 if s[0] <= d[0] else 1,
    "y-leg: sy<=ty NoC0": lambda s, d: 0 if s[1] <= d[1] else 1,
}

CELLS = {
    "q2073 40->8": (10, 4, 4, 8, 20),
    "q2070 40->10": (10, 4, 4, 10, 16),
}
for name, args in CELLS.items():
    trs = transfers(*args)
    print(name)
    report("  all NoC0", trs, [0] * len(trs))
    nocs = best(trs, iters=8000)
    report("  best per-run", trs, nocs)
    for (s, d, b), n in zip(trs, nocs):
        pass
    print(
        "   best assignment (src->dst noc):", " ".join(f"{s[0]},{s[1]}>{d[0]}:{n}" for (s, d, b), n in zip(trs, nocs))
    )
    for rname, rule in RULES.items():
        report("  " + rname, trs, [rule(s, d) for s, d, b in trs])
