"""Per-zone timing summary of one profiled run (perf tooling, no device): python3 zones.py <log name> [zone ...]
Reads the PROFILER CSV path from logs/<name>.log, takes the last run host ID, and prints per (RISC, zone): the median /
max over cores of the first start, the last end (us from the core's earliest kernel start) and the summed duration."""
import csv, os, statistics as st, sys
from collections import defaultdict

D = os.path.dirname(os.path.abspath(__file__))
log = open(os.path.join(D, "logs", sys.argv[1] + ".log")).read().splitlines()
p = [l.split()[-1] for l in log if "PROFILER CSV:" in l][-1]
rows = list(csv.reader(open(os.path.join(os.path.dirname(p), "profile_log_device.csv"))))[2:]
runs = sorted({int(r[7]) for r in rows})
run = runs[int(os.environ.get("ZRUN", "-1"))]
MHZ = 1350.0
ev = defaultdict(list)  # (core, risc, zone) -> [(t, type)]
for r in rows:
    if int(r[7]) != run:
        continue
    core = (int(r[1]), int(r[2]))
    ev[(core, r[3].strip(), r[10].strip())].append((int(r[5]), r[11].strip()))
t0 = {}
for (core, risc, z), e in ev.items():
    if z.endswith("-KERNEL"):
        s = min(t for t, ty in e if ty == "ZONE_START")
        t0[core] = min(t0.get(core, s), s)
want = sys.argv[2:]
agg = defaultdict(lambda: ([], [], []))
for (core, risc, z), e in ev.items():
    if want and z not in want and not z.endswith("-KERNEL"):
        continue
    e.sort()
    starts = [t for t, ty in e if ty == "ZONE_START"]
    ends = [t for t, ty in e if ty == "ZONE_END"]
    dur, stack = 0, []
    for t, ty in e:
        if ty == "ZONE_START":
            stack.append(t)
        elif stack:
            s = stack.pop()
            if not stack:
                dur += t - s
    a = agg[(risc, z)]
    a[0].append((min(starts) - t0[core]) / MHZ)
    a[1].append((max(ends) - t0[core]) / MHZ)
    a[2].append(dur / MHZ)
print(f"{'risc':8s} {'zone':22s} {'first_start med/max':>20s} {'last_end med/max':>18s} {'sum_dur med/max':>16s}  n")
for (risc, z), (s, e, d) in sorted(agg.items(), key=lambda kv: st.median(kv[1][1])):
    print(
        f"{risc:8s} {z:22s} {st.median(s):9.1f}/{max(s):6.1f}   {st.median(e):9.1f}/{max(e):6.1f} {st.median(d):8.1f}/{max(d):6.1f}  {len(s)}"
    )
