"""Per-core zone instances (start/end ns relative to first kernel start). Usage: percore.py csv zone1,zone2"""
import csv, sys, collections

p = sys.argv[1]
want = sys.argv[2].split(",")
f = open(p)
hdr = f.readline()
mhz = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
rows = list(csv.reader(f))[1:]
runs = sorted({int(r[7]) for r in rows if r[7].strip().isdigit()})
rid = str(runs[-1])
rows = [r for r in rows if r[7].strip() == rid]
t0 = min(int(r[5]) for r in rows)
open_ = {}
inst = collections.defaultdict(list)
for r in rows:
    core = (int(r[1]), int(r[2]))
    risc = r[3].strip()
    name = r[10].strip()
    typ = r[11].strip()
    t = int(r[5])
    if name not in want:
        continue
    k = (core, risc, name)
    if typ == "ZONE_START":
        open_[k] = t
    elif typ == "ZONE_END" and k in open_:
        s = open_.pop(k)
        inst[(core, name)].append(((s - t0) * 1000 / mhz, (t - t0) * 1000 / mhz))
cores = sorted({c for c, _ in inst}, key=lambda c: (c[1], c[0]))
for c in cores:
    print(c, " | ".join(f"{n}:" + ",".join(f"{a:.0f}-{b:.0f}" for a, b in inst[(c, n)]) for n in want))
