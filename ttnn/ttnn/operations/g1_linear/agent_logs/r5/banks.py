"""Per bank: members' B end (last rd_barrier end) and compute end. usage: banks.py csv layout.txt"""
import csv, sys, collections

path, lay = sys.argv[1], sys.argv[2]
layout = {}
for line in open(lay):
    if line.startswith("LAYOUT y"):
        parts = line.split()
        y = int(parts[2])
        for x, tok in enumerate(parts[3:]):
            b, n = tok.split(":")
            layout[(x, y)] = (int(b), int(n))
rows = []
with open(path) as f:
    f.readline()
    rows = list(csv.DictReader(f, skipinitialspace=True))
last = max(int(r["run host ID"]) for r in rows)
rows = [r for r in rows if int(r["run host ID"]) == last]
t0 = min(
    int(r["time[cycles since reset]"]) for r in rows if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
)
end = collections.defaultdict(dict)
for r in rows:
    if r["type"] != "ZONE_END":
        continue
    c = (int(r["core_x"]), int(r["core_y"]))
    t = (int(r["time[cycles since reset]"]) - t0) / 1350.0
    z = r["zone name"]
    end[c][z] = max(end[c].get(z, 0), t)
xs = sorted({c[0] for c in end})
ys = sorted({c[1] for c in end})
per = collections.defaultdict(list)
for (lx, ly), (b, n) in layout.items():
    c = (xs[lx], ys[ly])
    per[b].append((end[c].get("rd_barrier", 0), end[c].get("cmp_matmul", 0), n, ly, c))
for b in sorted(per):
    m = sorted(per[b])
    cols = sum(e[2] for e in m)
    print(
        f"bank {b}: cols {cols} members {len(m)}  B end min {m[0][0]:.1f} max {m[-1][0]:.1f}  cmp max {max(e[1] for e in m):.1f}  late: "
        + " ".join(f"r{e[3]}:{e[0]:.1f}/{e[1]:.1f}" for e in m[-4:])
    )
