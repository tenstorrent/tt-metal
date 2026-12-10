#!/usr/bin/env python3
"""linkload.py : NoC link-load model of the 40 -> 8 / 10 width-shard reshard on Blackhole p150b (this chip).

Physical columns of logical x 0..10: 1-6, 11-15 (profiler core_x); logical row r -> physical y = r + 2.
Torus 17 x 12. NoC0: +x first, then +y. NoC1: -y first, then -x. A transfer adds its bytes to every link it
crosses and to the target's ejection port of its NoC. Reports the busiest link (bytes, cycles at 64 B/cycle).
"""
import collections
import itertools
import random

PX = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15]
NX, NY = 17, 12


def phys(x, r):
    return PX[x], r + 2


def path(src, dst, noc):
    (x, y), (tx, ty) = src, dst
    links = []
    if noc == 0:
        while x != tx:
            links.append(("E", x, y))
            x = (x + 1) % NX
        while y != ty:
            links.append(("S", x, y))
            y = (y + 1) % NY
    else:
        while y != ty:
            links.append(("N", x, y))
            y = (y - 1) % NY
        while x != tx:
            links.append(("W", x, y))
            x = (x - 1) % NX
    links.append(("EJ%d" % noc, tx, ty))
    return links


def transfers(n_src_cols, n_src_rows, src_w, n_dst, dst_w, page=2048):
    """(src phys, dst phys, bytes) per run contiguous on both sides; source shard k on logical (k % cols, k // cols)."""
    out = []
    n_src = n_src_cols * n_src_rows
    for k in range(n_src):
        first = k * src_w
        p = first
        while p < first + src_w:
            t = p // dst_w
            end = min(first + src_w, (t + 1) * dst_w)
            out.append((phys(k % n_src_cols, k // n_src_cols), phys(t, 0), (end - p) * page))
            p = end
    return out


def load(trs, nocs):
    acc = collections.Counter()
    for (s, d, b), n in zip(trs, nocs):
        for l in path(s, d, n):
            acc[l] += b
    return acc


def report(name, trs, nocs):
    acc = load(trs, nocs)
    link, b = max(acc.items(), key=lambda kv: kv[1])
    print(f"{name:28s} max link {link} {b / 1024:6.1f} KB = {b / 64:6.0f} cyc")
    return b


def best(trs, iters=4000, seed=0):
    rng = random.Random(seed)
    nocs = [0] * len(trs)
    cur = max(load(trs, nocs).values())
    for _ in range(iters):
        i = rng.randrange(len(trs))
        nocs[i] ^= 1
        new = max(load(trs, nocs).values())
        if new <= cur:
            cur = new
        else:
            nocs[i] ^= 1
    return nocs


for name, args in {
    "q2073 40->8": (10, 4, 4, 8, 20),
    "q2070 40->10": (10, 4, 4, 10, 16),
}.items():
    trs = transfers(*args)
    print(name, len(trs), "runs")
    report("  all NoC0", trs, [0] * len(trs))
    report("  all NoC1", trs, [1] * len(trs))
    nocs = best(trs)
    report("  best per-run NoC", trs, nocs)
    # Halves: every run split in two, one half per NoC.
    halves = [(s, d, b // 2) for s, d, b in trs for _ in range(2)]
    report("  halves NoC0+NoC1", halves, [0, 1] * len(trs))
    report("  best per-half NoC", halves, best(halves))
    # Simple geometric rule: NoC1 when the source sits in the target's row east of it (no y leg, no x wrap on NoC1).
    rule = [1 if (s[1] == d[1] and s[0] > d[0]) else 0 for s, d, b in trs]
    report("  rule: same-row east->NoC1", trs, rule)
