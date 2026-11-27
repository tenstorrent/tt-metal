#!/usr/bin/env python3
"""#765: cross-chip skew in sulphur #6813's drained step (read-only): per block, each chip's kernel-time sum of the
block's 23 programs; skew cost = sum over blocks of (slowest chip - mean chip). Also sdpa and ag_matmul spread.
Usage: skew765.py <cell dir>"""
import collections, json, statistics as st, sys

KD = "DEVICE KERNEL DURATION [ns]"
d = sys.argv[1]
bychip = collections.defaultdict(list)
for line in open(d + "/progs.jsonl"):
    for chip, rid, cores, a in json.loads(line)["progs"]:
        if KD in a:
            bychip[chip].append((rid, a[KD][2]))
blk = collections.defaultdict(dict)  # block -> chip -> ns
pos = collections.defaultdict(lambda: collections.defaultdict(float))  # pos -> chip -> ns over blocks
for chip, seq in bychip.items():
    seq.sort()
    sd = [i for i, x in enumerate(seq) if x[1] > 5e6]
    b0 = sd[0] - 14
    for b in range(50):
        s = seq[b0 + 23 * b: b0 + 23 * b + 23]
        blk[b][chip] = sum(x[1] for x in s)
        for p, x in enumerate(s):
            pos[p][chip] += x[1]
mean = sum(st.mean(v.values()) for v in blk.values()) / 1e6
mx = sum(max(v.values()) for v in blk.values()) / 1e6
print("%s: blocks mean-chip %.1f ms, sum of per-block slowest %.1f ms, skew cost %.1f ms" % (d, mean, mx, mx - mean))
for p in (10, 14, 16, 21, 22):
    v = sorted(pos[p].values())
    print("  pos %2d per step ms: min %.1f median %.1f max %.1f" % (p, v[0] / 1e6, st.median(v) / 1e6, v[-1] / 1e6))
tot = {c: sum(pos[p][c] for p in pos) for c in bychip}
v = sorted(tot.values())
print("  per-chip block kernel sum ms: min %.1f median %.1f max %.1f" % (v[0] / 1e6, st.median(v) / 1e6, v[-1] / 1e6))
att = {c: pos[14][c] + pos[16][c] for c in bychip}
w = sorted(att.values())
print("  sdpa+to_out per chip ms: min %.1f max %.1f" % (w[0] / 1e6, w[-1] / 1e6))
