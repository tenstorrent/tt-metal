"""Per matmul core: end of item k (TRISC_2 c_item) as a grid (rows = core_y, cols = core_x), us from chip start.
usage: python3 item0_grid.py csv dev [k] [zone] [risc]"""
import csv, sys, collections

path, dev = sys.argv[1], int(sys.argv[2])
k = int(sys.argv[3]) if len(sys.argv) > 3 else 0
zone = sys.argv[4] if len(sys.argv) > 4 else "c_item"
risc = sys.argv[5] if len(sys.argv) > 5 else "TRISC_2"
with open(path) as f:
    next(f)
    r = csv.reader(f)
    hdr = [h.strip() for h in next(r)]
    rows = [x for x in r if int(x[3 if False else 0] or 0) >= 0]
I = {h: i for i, h in enumerate(hdr)}
rows = [x for x in rows if int(x[I["PCIe slot"]]) == dev]
last = max(int(x[I["run host ID"]]) for x in rows)
ev = [x for x in rows if int(x[I["run host ID"]]) == last]
ev.sort(key=lambda x: int(x[I["time[cycles since reset]"]]))
t0 = min(int(x[I["time[cycles since reset]"]]) for x in ev if x[I["zone name"]].endswith("-KERNEL"))
open_, z = {}, collections.defaultdict(list)
for x in ev:
    key = (int(x[I["core_x"]]), int(x[I["core_y"]]), x[I["RISC processor type"]], x[I["zone name"]])
    t = int(x[I["time[cycles since reset]"]])
    if x[I["type"]] == "ZONE_START":
        open_.setdefault(key, []).append(t)
    elif x[I["type"]] == "ZONE_END" and open_.get(key):
        z[key].append((open_[key].pop(), t))
cells = {(cx, cy): v[k] for (cx, cy, rr, zz), v in z.items() if zz == zone and rr == risc and len(v) > k}
xs = sorted({c[0] for c in cells})
ys = sorted({c[1] for c in cells})
print(f"dev {dev} {risc} {zone}[{k}] end (start) us")
for y in ys:
    print(f"y{y:2d} " + " ".join(f"{(cells[(x,y)][1]-t0)/1350:5.1f}" if (x, y) in cells else "  -  " for x in xs))
