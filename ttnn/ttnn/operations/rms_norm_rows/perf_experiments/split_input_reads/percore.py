"""Per-core grid map of one zone's duration (us) from profile_log_device.csv. usage: percore.py csv RISC ZONE"""
import csv, sys, collections

p, risc_want, zone = sys.argv[1:4]
f = open(p)
hdr = f.readline()
mhz = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
rows = list(csv.reader(f))[1:]
runs = sorted({int(r[7]) for r in rows if r[7].strip().isdigit()})
rid = str(runs[-1])
open_ = {}
dur = collections.defaultdict(int)
for r in rows:
    if r[7].strip() != rid or r[3].strip() != risc_want or r[10].strip() != zone:
        continue
    core = (int(r[1]), int(r[2]))
    t = int(r[5])
    if r[11].strip() == "ZONE_START":
        open_[core] = t
    elif core in open_:
        dur[core] += t - open_.pop(core)
xs = sorted({c[0] for c in dur})
ys = sorted({c[1] for c in dur})
print("phys core x ->", xs)
for y in ys:
    print(f"y={y:2}", " ".join(f"{dur[(x, y)] / mhz:5.1f}" if (x, y) in dur else "    -" for x in xs))
