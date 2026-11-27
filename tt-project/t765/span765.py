#!/usr/bin/env python3
"""#765: device idle inside the profiled step (kernel timestamps, cycles at 1.35 GHz), from sulphur #6813's
progs.jsonl (read-only): span from the first program's kernel start to the last one's end, total idle between
consecutive programs, and where the largest idle stretches sit. Usage: span765.py <cell dir> <step wall s>"""
import collections, json, statistics as st, sys

KD, CLK = "DEVICE KERNEL DURATION [ns]", 1.35e3  # cycles per us
d, wall = sys.argv[1], float(sys.argv[2])
bychip = collections.defaultdict(list)
for line in open(d + "/progs.jsonl"):
    for chip, rid, cores, a in json.loads(line)["progs"]:
        if KD in a:
            bychip[chip].append((rid, a[KD]))
spans, idles, where = [], [], collections.Counter()
for chip, seq in bychip.items():
    seq.sort()
    sd = [i for i, x in enumerate(seq) if x[1][2] > 5e6]
    b0, b1 = sd[0] - 14, sd[-1] + 9
    spans.append((seq[-1][1][1] - seq[0][1][0]) / CLK)
    idle = 0
    end = seq[0][1][1]
    for i in range(1, len(seq)):
        g = (seq[i][1][0] - end) / CLK
        if g > 0:
            idle += g
            zone = "pre" if i <= b0 else "post" if i > b1 else "block-boundary" if (i - b0) % 23 == 0 else "in-block"
            where[zone] += g
        end = max(end, seq[i][1][1])
    idles.append(idle)
n = len(bychip)
print("== %s chips %d programs/chip %s" % (d, n, sorted(set(len(s) for s in bychip.values()))))
print("  step wall %.1f ms; device span of profiled step %.1f ms (median chip); idle inside span %.1f ms" % (
    wall * 1e3, st.median(spans) / 1e3, st.median(idles) / 1e3))
for z, g in where.most_common():
    print("  idle %-15s %.2f ms per chip" % (z, g / n / 1e3))
