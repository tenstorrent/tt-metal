"""summary.py: per (grid, case, variant) the median over processes of new / stock / ratio from logs/medians.txt."""
import re, statistics as st, sys
from collections import defaultdict

d = defaultdict(lambda: defaultdict(list))
for line in open(sys.argv[1] if len(sys.argv) > 1 else "logs/medians.txt"):
    m = re.match(r"(\w+?)_(\w+?)_(\w+)_(\d+): side=(\w+) .*median_2..N=([\d.]+)", line)
    if m and not line.startswith("smoke"):
        g, c, v, r, side, ns = m.groups()
        d[(g, c, v)][side].append(float(ns))
for k in sorted(d):
    s, n = d[k]["stock"], d[k]["new"]
    rat = [a / b for a, b in zip(n, s)]
    print(
        f"{k[0]:5} {k[1]:6} {k[2]:6} n={len(n)} new={st.median(n):7.0f} stock={st.median(s):7.0f} new/stock={st.median(rat):.3f}  new_runs={[int(x) for x in n]}"
    )
