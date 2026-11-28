"""Per-core map of one zone's last end (us from the core's kernel start): python3 coremap.py <log name> <risc> <zone>"""
import csv, os, sys
from collections import defaultdict

D = os.path.dirname(os.path.abspath(__file__))
log = open(os.path.join(D, "logs", sys.argv[1] + ".log")).read().splitlines()
p = [l.split()[-1] for l in log if "PROFILER CSV:" in l][-1]
rows = list(csv.reader(open(os.path.join(os.path.dirname(p), "profile_log_device.csv"))))[2:]
run = max(int(r[7]) for r in rows)
t0, end = {}, defaultdict(int)
for r in rows:
    if int(r[7]) != run:
        continue
    core = (int(r[1]), int(r[2]))
    z = r[10].strip()
    t = int(r[5])
    if z.endswith("-KERNEL") and r[11].strip() == "ZONE_START":
        t0[core] = min(t0.get(core, t), t)
    if r[3].strip() == sys.argv[2] and z == sys.argv[3] and r[11].strip() == "ZONE_END":
        end[core] = max(end[core], t)
xs = sorted({c[0] for c in t0})
ys = sorted({c[1] for c in t0})
print("y\\x " + " ".join(f"{x:6d}" for x in xs))
for y in ys:
    print(f"{y:3d} " + " ".join(f"{(end[(x,y)]-t0[(x,y)])/1350:6.1f}" if (x, y) in end else "     -" for x in xs))
