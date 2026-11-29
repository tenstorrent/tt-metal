import csv, sys, collections

f = sys.argv[1]
rows = list(csv.reader(open(f)))[2:]
dev = rows[0][0]
ev = collections.defaultdict(list)
zones = collections.defaultdict(list)
t0 = None
for r in rows:
    if r[0] != dev:
        continue
    t = int(r[5])
    t0 = t if t0 is None or t < t0 else t0
for r in rows:
    if r[0] != dev:
        continue
    name = r[10]
    core = (int(r[1]), int(r[2]))
    t = (int(r[5]) - t0) / 1350
    if name.startswith("RW-") or name.startswith("RX-"):
        ev[(core, r[3], name)].append(t)
    if name in ("SE-RTRLD", "SE-RTROUT"):
        zones[(core, r[3], name)].append((r[11], t))
keys = sorted(set((k[0], k[1]) for k in ev))
print("cores with RW/RX:", len(keys))
for k in keys[:3]:
    print(k)
    for n in sorted(set(kk[2] for kk in ev if (kk[0], kk[1]) == k)):
        print(" ", n, " ".join(f"{x:.1f}" for x in ev[(k[0], k[1], n)][:20]))
zs = [(k, v) for k, v in zones.items()]
for k, v in sorted(zs)[:4]:
    print(k, [(a, round(b, 1)) for a, b in v[:6]])
