# timeline.py <profile_log_device.csv> [launch index, default: median-duration launch among launches 2..]
# Per core: start/end (cycles, relative to the launch's first kernel start) of BRISC/NCRISC kernel
# zones and of every user zone (first occurrence start, last occurrence end, count).
import csv, sys, statistics
from collections import defaultdict

path = sys.argv[1]
rows = list(csv.reader(open(path)))[2:]
by_run = defaultdict(list)
for r in rows:
    by_run[int(r[7])].append(r)
runs = sorted(by_run)


def analyze(run):
    ev = defaultdict(dict)  # (x,y,risc,zone) -> [starts, ends]
    for r in by_run[run]:
        x, y, risc, t, zone, typ = int(r[1]), int(r[2]), r[3], int(r[5]), r[10], r[11]
        d = ev[(x, y, risc, zone)]
        d.setdefault(typ, []).append(t)
    starts = [min(v["ZONE_START"]) for k, v in ev.items() if k[3].endswith("-KERNEL") and "ZONE_START" in v]
    ends = [max(v["ZONE_END"]) for k, v in ev.items() if k[3].endswith("-KERNEL") and "ZONE_END" in v]
    return ev, min(starts), max(ends)


durs = [(analyze(r)[2] - analyze(r)[1], r) for r in runs[1:]]
if len(sys.argv) > 2:
    run = runs[int(sys.argv[2])]
else:
    durs.sort()
    run = durs[len(durs) // 2][1]
ev, t0, t1 = analyze(run)
print(
    f"run {run}: kernel span {t1-t0} cyc ({(t1-t0)/1.35:.0f} ns); launches {len(runs)}; median-of-2.. {statistics.median(d for d,_ in durs)} cyc"
)
cores = sorted({(k[0], k[1]) for k in ev})
for c in cores:
    parts = []
    for (x, y, risc, zone), v in sorted(ev.items(), key=lambda kv: (min(kv[1].get("ZONE_START", [0])))):
        if (x, y) != c or zone.endswith("-FW"):
            continue
        s = v.get("ZONE_START", [])
        e = v.get("ZONE_END", [])
        if not s or not e:
            continue
        tag = risc[0] + ":" + zone.replace("G6C-", "").replace("-KERNEL", "K")
        parts.append(f"{tag} {min(s)-t0}-{max(e)-t0}" + (f"x{len(s)}" if len(s) > 1 else ""))
    print(f"({c[0]:2d},{c[1]:2d}) " + " | ".join(parts))
