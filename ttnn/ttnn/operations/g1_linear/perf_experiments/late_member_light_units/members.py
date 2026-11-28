"""Per bank member table: logical core, cols, B end (last rd_barrier end), compute end (cmp_matmul), writer end.
usage: members.py <profile_log_device.csv> <layout.txt> [summary]"""
import csv, sys, collections

path, lay = sys.argv[1], sys.argv[2]
summary = len(sys.argv) > 3
layout = {}
for line in open(lay):
    if line.startswith("LAYOUT y"):
        p = line.split()
        y = int(p[2])
        for x, tok in enumerate(p[3:]):
            b, n = tok.split(":")
            layout[(x, y)] = (int(b), int(n))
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
allend = 0
for (lx, ly), (b, n) in layout.items():
    if not n:
        continue
    c = (xs[lx], ys[ly])
    e = end[c]
    kend = max(v for k, v in e.items() if k.endswith("-KERNEL")) if e else 0
    allend = max(allend, kend)
    per[b].append((e.get("rd_barrier", 0), e.get("cmp_matmul", 0), kend, n, lx, ly))
print(f"max kernel end {allend:.2f} us")
for b in sorted(per):
    m = sorted(per[b])
    print(
        f"bank {b}: B end {m[0][0]:.1f}..{m[-1][0]:.1f}  cmp max {max(e[1] for e in m):.1f}  kern max {max(e[2] for e in m):.1f}"
    )
    if not summary:
        for e in m:
            print(f"   ({e[4]:2d},{e[5]}) w{e[3]}  B {e[0]:5.1f}  cmp {e[1]:5.1f}  end {e[2]:5.1f}")
    else:
        print("   late4: " + " ".join(f"({e[4]},{e[5]})w{e[3]}:{e[0]:.1f}/{e[1]:.1f}" for e in m[-4:]))
