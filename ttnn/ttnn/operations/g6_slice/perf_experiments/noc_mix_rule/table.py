"""table.py [prefix]: per (rule, cell) the new and stock medians of each process + median across processes."""
import re, statistics, sys
from collections import defaultdict

pre = sys.argv[1] if len(sys.argv) > 1 else "lead"
d = defaultdict(lambda: {"new": [], "stock": []})
for line in open("logs/medians.txt"):
    m = re.match(rf"(\w+?)_{pre}_(\w+?)_(\d+): side=(\w+) .*median_2..N=([\d.]+)", line)
    if m:
        d[(m.group(1), m.group(2))][m.group(4)].append(float(m.group(5)))
cells = sorted({c for _, c in d})
rules = sorted({r for r, _ in d})
for c in cells:
    for r in rules:
        v = d.get((r, c))
        if not v or not v["new"]:
            continue
        n, s = v["new"], v["stock"]
        ms = statistics.median(s) if s else float("nan")
        print(
            f"{c:7s} {r:6s} new {'/'.join(str(int(x)) for x in n):24s} med {statistics.median(n):6.0f}  stock med {ms:6.0f}  ratio {statistics.median(n)/ms:.3f}"
        )
