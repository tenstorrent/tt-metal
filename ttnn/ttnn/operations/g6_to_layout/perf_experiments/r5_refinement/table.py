# table.py <bench output> <variant names...>: one line per case, each variant's median and ratio to the first.
import re, sys

names = sys.argv[2:]
cur = None
v = []
for l in open(sys.argv[1]):
    if l.startswith("=="):
        cur, v = l.split()[1], []
    m = re.match(r"block(\d+): median=(\d+)", l)
    if m:
        v.append(int(m.group(2)))
        if len(v) == len(names):
            print(f"{cur:6s} " + " ".join(f"{n}={x:8d} ({x / v[0]:.3f})" for n, x in zip(names, v)))
