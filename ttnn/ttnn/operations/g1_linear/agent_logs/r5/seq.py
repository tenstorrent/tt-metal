"""Per-core sequence of zone (start,end) us for the last op. usage: seq.py csv zone [x,y ...]"""
import csv, sys, collections

path, zone = sys.argv[1], sys.argv[2]
sel = [tuple(map(int, s.split(","))) for s in sys.argv[3:]]
rows = []
with open(path) as f:
    f.readline()
    for r in csv.DictReader(f, skipinitialspace=True):
        rows.append(r)
last = max(int(r["run host ID"]) for r in rows)
rows = [r for r in rows if int(r["run host ID"]) == last]
t0 = min(
    int(r["time[cycles since reset]"]) for r in rows if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
)
seq = collections.defaultdict(list)
for r in sorted(rows, key=lambda r: int(r["time[cycles since reset]"])):
    if r["zone name"] != zone:
        continue
    c = (int(r["core_x"]), int(r["core_y"]))
    t = (int(r["time[cycles since reset]"]) - t0) / 1350.0
    if r["type"] == "ZONE_START":
        seq[(c, r["RISC processor type"])].append([t, None])
    else:
        seq[(c, r["RISC processor type"])][-1][1] = t
for (c, risc), s in sorted(seq.items(), key=lambda kv: (kv[0][0][1], kv[0][0][0])):
    if sel and c not in sel:
        continue
    print(c, risc, " ".join(f"{a:.1f}-{b:.1f}" for a, b in s))
