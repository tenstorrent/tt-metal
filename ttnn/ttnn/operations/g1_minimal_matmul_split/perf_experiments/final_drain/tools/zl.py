import csv, sys, collections, statistics

path, run, risc, zone = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 6
f = open(path)
next(f)
rd = csv.reader(f)
next(rd)
ev = collections.defaultdict(list)
open_ = {}
kstart = {}
for r in rd:
    if r[7].strip() != run:
        continue
    core = (int(r[1]), int(r[2]))
    rs = r[3].strip()
    t = int(r[5])
    name = r[10].strip()
    typ = r[11].strip()
    if name.endswith("-KERNEL"):
        if typ == "ZONE_START":
            kstart[(core, rs)] = t
        continue
    k = (core, rs, name)
    if typ == "ZONE_START":
        open_[k] = t
    elif k in open_:
        ev[k].append((open_.pop(k), t))
t0 = min(kstart.values())
us = lambda t: (t - t0) / 1350
cores = sorted({c for c, _ in kstart})
cnt = collections.Counter(len(ev[(c, risc, zone)]) for c in cores)
print("zone count per core:", dict(cnt))
L = [ev[(c, risc, zone)][-n:] for c in cores if len(ev[(c, risc, zone)]) >= n]
for i in range(n):
    st = [us(z[i][0]) for z in L]
    du = [us(z[i][1]) - us(z[i][0]) for z in L]
    print(
        f"[-{n-i}] start med {statistics.median(st):7.1f} min {min(st):7.1f} max {max(st):7.1f} | dur med {statistics.median(du):5.2f} max {max(du):5.2f}"
    )
