"""coremap.py <log> [zone] [risc]: per physical core (x,y), the kernel end (us from the earliest kernel start), or a zone's summed duration."""
import csv, os, sys
from collections import defaultdict

D = os.path.dirname(os.path.abspath(__file__))
p = [l.split()[-1] for l in open(os.path.join(D, "logs", sys.argv[1] + ".log")) if "PROFILER CSV:" in l][-1]
rows = list(csv.reader(open(os.path.join(os.path.dirname(p), "profile_log_device.csv"))))[2:]
run = max(int(r[7]) for r in rows)
zone = sys.argv[2] if len(sys.argv) > 2 else None
risc = sys.argv[3] if len(sys.argv) > 3 else None
t0 = None
ends = defaultdict(int)
dur = defaultdict(int)
st = {}
for r in rows:
    if int(r[7]) != run:
        continue
    c = (int(r[1]), int(r[2]))
    z = r[10].strip()
    t = int(r[5])
    ty = r[11].strip()
    rk = r[3].strip()
    if z.endswith("-KERNEL"):
        if ty == "ZONE_START":
            t0 = t if t0 is None else min(t0, t)
        else:
            ends[c] = max(ends[c], t)
    if zone and z == zone and (risc is None or rk == risc):
        k = (c, rk)
        if ty == "ZONE_START":
            st[k] = t
        elif k in st:
            dur[c] += t - st.pop(k)
xs = sorted({c[0] for c in ends})
ys = sorted({c[1] for c in ends})
print("y\\x " + " ".join(f"{x:6d}" for x in xs))
for y in ys:
    vals = [(dur if zone else ends).get((x, y)) for x in xs]
    print(f"{y:3d} " + " ".join(f"{((v - (0 if zone else t0)) / 1350):6.1f}" if v else "     -" for v in vals))
