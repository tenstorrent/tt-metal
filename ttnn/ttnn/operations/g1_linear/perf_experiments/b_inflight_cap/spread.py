"""Per bank: member (cols > 0) B-end spread (last rd_barrier end) and compute end. usage: spread.py <profile_log_device.csv> <layout.txt>"""
import csv, sys, collections

path, lay = sys.argv[1], sys.argv[2]
layout = {}
for line in open(lay):
    if line.startswith("LAYOUT y"):
        p = line.split()
        for x, tok in enumerate(p[3:]):
            b, n = tok.split(":")
            layout[(x, int(p[2]))] = (int(b), int(n))
f = open(path)
f.readline()
rows = list(csv.DictReader(f, skipinitialspace=True))
last = max(int(r["run host ID"]) for r in rows)
rows = [r for r in rows if int(r["run host ID"]) == last]
t0 = min(
    int(r["time[cycles since reset]"]) for r in rows if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
)
end = collections.defaultdict(dict)
for r in rows:
    if r["type"] == "ZONE_END":
        c = (int(r["core_x"]), int(r["core_y"]))
        t = (int(r["time[cycles since reset]"]) - t0) / 1350.0
        end[c][r["zone name"]] = max(end[c].get(r["zone name"], 0), t)
xs, ys = sorted({c[0] for c in end}), sorted({c[1] for c in end})
per = collections.defaultdict(list)
for (lx, ly), (b, n) in layout.items():
    if n:
        e = end[(xs[lx], ys[ly])]
        per[b].append((e.get("rd_barrier", 0), e.get("cmp_matmul", 0)))
allb, allc = [], []
for b in sorted(per):
    m = sorted(per[b])
    allb += [v[0] for v in m]
    allc += [v[1] for v in m]
    print(
        f"bank {b}: {len(m)} members  B end {m[0][0]:.1f}..{m[-1][0]:.1f} (spread {m[-1][0]-m[0][0]:.1f})  cmp end max {max(v[1] for v in m):.1f}"
    )
print(f"ALL: B end {min(allb):.1f}..{max(allb):.1f}  cmp end {min(allc):.1f}..{max(allc):.1f}")
