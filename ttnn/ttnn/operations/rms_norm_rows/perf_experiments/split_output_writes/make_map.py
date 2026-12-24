"""Derive a per-core writer fraction (SPLIT_MAP) from two writes-alone runs:
baseline (all NoC1, BRISC WR-out over block_cols tiles) and half split (NCRISC RD-out over block_cols/2 tiles).
f = b / (a + b), a = NoC1 ns/tile, b = NoC0 ns/tile. usage: make_map.py base_csv half_csv"""
import csv, sys, collections


def zone(p, risc_want, name):
    f = open(p)
    f.readline()
    rows = list(csv.reader(f))[1:]
    runs = sorted({int(r[7]) for r in rows if r[7].strip().isdigit()})
    rid = str(runs[-1])
    o = {}
    d = collections.defaultdict(int)
    for r in rows:
        if r[7].strip() != rid or r[3].strip() != risc_want or r[10].strip() != name:
            continue
        c = (int(r[1]), int(r[2]))
        t = int(r[5])
        if r[11].strip() == "ZONE_START":
            o[c] = t
        elif c in o:
            d[c] += t - o.pop(c)
    return d


a = zone(sys.argv[1], "BRISC", "WR-out")
b = zone(sys.argv[2], "NCRISC", "RD-out")
PX = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14]
out = []
for (x, y), ta in sorted(a.items()):
    fa, fb = ta / 30, b[(x, y)] / 15
    f = fb / (fa + fb)
    out.append(f"{PX.index(x)},{y - 2}:{f:.3f}")
print(";".join(out))
