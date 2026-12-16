#!/usr/bin/env python3
"""Misses by the letter of a cell with value over bar: python3 overbar1971.py <cell> [<cell> ...]

Reads read/<cell>/judge-<cell>.txt (judge1971.py's output) and prints one line a miss: line, seed, value, bar, value over
bar; '>=1.5' marks a miss at 1.5 times its bar or more (update of 11:22 PST 12-16, message id 6722). The bars are the
ones of the cell's own job (off's seed spread there). VBench lines print the distance under the bar in off's seed SDs.
"""
import re, sys

D = "/home/smarton/fasth3/data/t1971/read"
for cell in sys.argv[1:]:
    seeds = list(range(45, 51)) if cell.endswith("n") else [42, 43, 44]
    for line in open("%s/%s/judge-%s.txt" % (D, cell, cell)):
        if "MISS" not in line or line.startswith("MISSES"):
            continue
        name = re.split(r"\s{2,}|:", line.strip())[0].strip()
        if line.startswith("VB "):
            m = re.search(r"off mean ([\d.]+) sd ([\d.]+) \| on mean ([\d.]+) \| bar ([\d.]+)", line)
            off, sd, on, bar = map(float, m.groups())
            # off's seed SD can be 0 (dynamic_degree 1.0 on every seed): then the bar is off's mean itself
            under = "%.2f SD under off's mean (bar at 1 SD)" % ((off - on) / sd) if sd else \
                "%.4f under off's mean (off's SD is 0, the bar is off's mean)" % (off - on)
            print("%s | %s | seeds mean | on %.4f | bar %.4f | %s%s"
                  % (cell, name, on, bar, under, " [device row: CPU rescore]" if "NEAR" in line else ""))
            continue
        miss = [int(s) for s in re.findall(r"s(\d+)", line.split("MISS")[1])]
        if line.startswith("background ratio"):
            vals = [float(x) for x in line.split(":")[1].split("|")[0].split()]
            lo, hi = map(float, re.search(r"band (-?[\d.]+)-([\d.]+)", line).groups())
            for s in miss:
                v = vals[seeds.index(s)]
                print("%s | background ratio on / off | s%d | %.3f | limit %.3f | %.2f times%s"
                      % (cell, s, v, hi if v > hi else lo, v / hi if v > hi else lo / v, " >=1.5" if v / hi >= 1.5 else ""))
            continue
        vals = [float(x) for x in line.split("diff")[1].split("|")[0].split()]
        bar = float(re.search(r"bar ([\d.]+)", line).group(1))
        for s in miss:
            v = vals[seeds.index(s)]
            print("%s | %s | s%d | %+.3g | bar %.3g | %.2f times%s"
                  % (cell, name, s, v, bar, abs(v) / bar, " >=1.5" if abs(v) / bar >= 1.5 else ""))
