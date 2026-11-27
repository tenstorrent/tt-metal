import csv, sys, collections

path, run = sys.argv[1], sys.argv[2]
f = open(path)
next(f)
rd = csv.reader(f)
next(rd)
ev = collections.defaultdict(list)
open_ = {}
kstart = {}
kend = {}
for r in rd:
    if r[7].strip() != run:
        continue
    core = (int(r[1]), int(r[2]))
    rs = r[3].strip()
    t = int(r[5])
    name = r[10].strip()
    typ = r[11].strip()
    if name.endswith("-KERNEL"):
        (kstart if typ == "ZONE_START" else kend)[(core, rs)] = t
        continue
    k = (core, rs, name)
    if typ == "ZONE_START":
        open_[k] = t
    elif k in open_:
        ev[k].append((open_.pop(k), t))
t0 = min(kstart.values())
us = lambda t: (t - t0) / 1350
xs = sorted({c[0] for c, _ in kstart})
ys = sorted({c[1] for c, _ in kstart})


def grid(title, fn):
    print(title)
    print("y\\x " + " ".join(f"{x:5d}" for x in xs))
    for y in ys:
        row = []
        for x in xs:
            c = (x, y)
            try:
                row.append(f"{fn(c):5.1f}")
            except Exception:
                row.append("    .")
        print(f"{y:3d} " + " ".join(row))


W = lambda c: ev[(c, "BRISC", "wr_write")][-6:]
R = lambda c: ev[(c, "NCRISC", "rd_tail_batch")][-6:]
grid("writer(NoC1) busy us, sum over last block batches", lambda c: sum(us(e) - us(s) for s, e in W(c)))
grid("reader(NoC0) busy us, sum over last block batches", lambda c: sum(us(e) - us(s) for s, e in R(c)))
