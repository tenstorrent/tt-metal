"""Median of the per-pair dispatch/push ratios from spike_ab logs: python pair_ratio.py <tag> <pairs>."""
import re, statistics, sys

S = "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad"
tag, pairs = sys.argv[1], int(sys.argv[2])
pat = re.compile(r"sparse MLA (.+?) (untraced|traced): ([0-9.]+) ms")


def read(arm, i):
    out = {}
    for line in open(f"{S}/spike_{tag}_{arm}{i}.log"):
        m = pat.search(line)
        if m and "outside" not in line:
            out[(m.group(1), m.group(2))] = float(m.group(3))
    return out


ratios = {}
for i in range(1, pairs + 1):
    a, b = read("A", i), read("B", i)
    for k in a:
        if k in b:
            ratios.setdefault(k, []).append(b[k] / a[k])
for (case, mode), r in sorted(ratios.items()):
    print(f"{case:40s} {mode:9s} median {statistics.median(r):.3f}  ({' '.join(f'{x:.3f}' for x in r)})")
