"""Per-core writer read share (SPLIT_RD_MAP) from a 50/50 split profile: f = t0 / (t0 + t1), t1 = BRISC WR-x
(NoC1 half), t0 = NCRISC RD-x minus RD-x-peer-wait (NoC0 half). usage: make_rd_map.py csv"""
import csv, sys, collections


def zone(p, risc_want, name):
    f = open(p)
    f.readline()
    rows = list(csv.reader(f))[1:]
    runs = sorted({int(r[7]) for r in rows if r[7].strip().isdigit()})
    rid = str(runs[-1])
    o, d = {}, collections.defaultdict(int)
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


p = sys.argv[1]
t1 = zone(p, "BRISC", "WR-x")
rx = zone(p, "NCRISC", "RD-x")
pw = zone(p, "NCRISC", "RD-x-peer-wait")
PX = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14]
out = []
for (x, y), a in sorted(t1.items()):
    b = rx[(x, y)] - pw.get((x, y), 0)
    out.append(f"{PX.index(x)},{y - 2}:{b / (a + b):.3f}")
print(";".join(out))
