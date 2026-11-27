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
    risc = r[3].strip()
    t = int(r[5])
    name = r[10].strip()
    typ = r[11].strip()
    if name.endswith("-KERNEL"):
        (kstart if typ == "ZONE_START" else kend)[(core, risc)] = t
        continue
    k = (core, risc, name)
    if typ == "ZONE_START":
        open_[k] = t
    elif k in open_:
        ev[k].append((open_.pop(k), t))
t0 = min(kstart.values())
us = lambda t: (t - t0) / 1350
xs = sorted({c[0] for c, _ in kstart})
ys = sorted({c[1] for c, _ in kstart})
print("end time (max BRISC/NCRISC) - 900:")
print("y\\x " + " ".join(f"{x:4d}" for x in xs))
for y in ys:
    row = []
    for x in xs:
        c = (x, y)
        if (c, "BRISC") in kend:
            row.append(f"{max(us(kend[(c,'BRISC')]),us(kend[(c,'NCRISC')]))-900:4.0f}")
        else:
            row.append("   .")
    print(f"{y:3d} " + " ".join(row))
# writer timeline on slowest and a fast core, last block
for c in [(15, 9), (3, 11), (7, 5)]:
    if (c, "BRISC") not in kend:
        continue
    print(
        c,
        "wr_wait_out/wr_write last 6:",
        [(round(us(s), 1), round(us(e), 1)) for s, e in ev[(c, "BRISC", "wr_write")][-6:]],
    )
    print("   wait:", [(round(us(s), 1), round(us(e), 1)) for s, e in ev[(c, "BRISC", "wr_wait_out")][-6:]])
    print(
        "   tail_wait_reader:", [(round(us(s), 1), round(us(e), 1)) for s, e in ev[(c, "BRISC", "wr_tail_wait_reader")]]
    )
