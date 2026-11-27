import csv, sys, collections, statistics

path, run = sys.argv[1], sys.argv[2]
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
    risc = r[3].strip()
    t = int(r[5])
    name = r[10].strip()
    typ = r[11].strip()
    if name.endswith("-KERNEL"):
        if typ == "ZONE_START":
            kstart[(core, risc)] = t
        continue
    k = (core, risc, name)
    if typ == "ZONE_START":
        open_[k] = t
    elif k in open_:
        ev[k].append((open_.pop(k), t))
t0 = min(kstart.values())
cores = sorted({c for c, _ in kstart})
W = [ev[(c, "TRISC_0", "cmp_wait_in")] for c in cores]
n = len(W[0])
print("deliveries", n, set(len(w) for w in W))
tot = [sum(e - s for s, e in w) / 1350 for w in W]
print("total wait per core: min/med/max", round(min(tot), 1), round(statistics.median(tot), 1), round(max(tot), 1))
print("idx  start_med  wait_med  wait_max  (us)")
for i in range(n):
    st = [(w[i][0] - t0) / 1350 for w in W]
    d = [(w[i][1] - w[i][0]) / 1350 for w in W]
    print(i, round(statistics.median(st), 1), round(statistics.median(d), 2), round(max(d), 2))
