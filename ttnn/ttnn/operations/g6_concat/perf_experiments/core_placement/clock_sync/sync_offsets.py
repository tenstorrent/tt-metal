# sync_offsets.py <profile_log_device.csv>: per core (physical x,y), median over launches 2.. of
# (KERNEL start - min over cores) and (SYNC zone start - min over cores), printed as two grids.
import csv, statistics, sys
from collections import defaultdict

rows = list(csv.reader(open(sys.argv[1])))[2:]
ks = defaultdict(dict)
ss = defaultdict(dict)
for r in rows:
    run, c, t, name, typ = int(r[7]), (int(r[1]), int(r[2])), int(r[5]), r[10], r[11]
    if typ != "ZONE_START":
        continue
    if name == "NCRISC-KERNEL":
        ks[run][c] = min(t, ks[run].get(c, t))
    elif name == "SYNC":
        ss[run][c] = min(t, ss[run].get(c, t))
runs = sorted(ss)[1:]


def grid(d):
    rel = defaultdict(list)
    for run in runs:
        t0 = min(d[run].values())
        for c, t in d[run].items():
            rel[c].append(t - t0)
    return {c: statistics.median(v) for c, v in rel.items()}


K, S = grid(ks), grid(ss)
xs = sorted({c[0] for c in K})
ys = sorted({c[1] for c in K})
for title, g in (("KERNEL start offset", K), ("SYNC offset (after one multicast)", S)):
    vals = list(g.values())
    print(f"{title}: spread {max(vals) - min(vals):.0f} cycles over {len(vals)} cores, launches {len(runs)}")
    print("y\\x " + " ".join(f"{x:5d}" for x in xs))
    for y in ys:
        print(f"{y:3d} " + " ".join(f"{g[(x, y)]:5.0f}" if (x, y) in g else "    ." for x in xs))
# correlation of the two patterns
common = sorted(set(K) & set(S))
kx = [K[c] for c in common]
sx = [S[c] for c in common]
mk, ms = statistics.mean(kx), statistics.mean(sx)
cov = sum((a - mk) * (b - ms) for a, b in zip(kx, sx))
vk = sum((a - mk) ** 2 for a in kx)
vs = sum((b - ms) ** 2 for b in sx)
print(f"corr(KERNEL offset, SYNC offset) = {cov / (vk * vs) ** 0.5:.3f}; slope = {cov / vk:.3f}")
