import csv, sys, collections

path, run = sys.argv[1], sys.argv[2]
cores = [tuple(map(int, c.split(","))) for c in sys.argv[3:]]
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
for c in cores:
    print(
        c, "ends BR %.1f NC %.1f T2 %.1f" % (us(kend[(c, "BRISC")]), us(kend[(c, "NCRISC")]), us(kend[(c, "TRISC_2")]))
    )
    for rs, z in [
        ("BRISC", "wr_wait_out"),
        ("BRISC", "wr_write"),
        ("BRISC", "wr_tail_wait_reader"),
        ("NCRISC", "rd_tail_batch"),
        ("NCRISC", "rd_tail_write"),
        ("TRISC_2", "cmp_out_tail"),
    ]:
        print("  %-8s %-20s" % (rs, z), [(round(us(s), 1), round(us(e), 1)) for s, e in ev[(c, rs, z)][-6:]])
