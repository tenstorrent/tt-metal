"""rounds.py <log> [run index ...]: per B round, the median / max over cores of the round's delivery end (us from the
earliest kernel start): NCRISC line_recv / line_send ends (line stream) or coop_wait ends (coop)."""
import csv, os, statistics as st, sys
from collections import defaultdict

D = os.path.dirname(os.path.abspath(__file__))
p = [l.split()[-1] for l in open(os.path.join(D, "logs", sys.argv[1] + ".log")) if "PROFILER CSV:" in l][-1]
rows = list(csv.reader(open(os.path.join(os.path.dirname(p), "profile_log_device.csv"))))[2:]
runs = sorted({int(r[7]) for r in rows})
for ri in [int(x) for x in sys.argv[2:]] or range(len(runs)):
    run = runs[ri]
    t0 = None
    ends = defaultdict(list)
    for r in rows:
        if int(r[7]) != run:
            continue
        z, t, ty, rk = r[10].strip(), int(r[5]), r[11].strip(), r[3].strip()
        c = (int(r[1]), int(r[2]))
        if z.endswith("-KERNEL") and ty == "ZONE_START":
            t0 = t if t0 is None else min(t0, t)
        if rk == "NCRISC" and z in ("line_recv", "line_send", "coop_wait") and ty == "ZONE_END":
            ends[c].append(t)
    n = min(len(v) for v in ends.values())
    med = [st.median(sorted(v)[k] for v in ends.values()) for k in range(n)]
    mx = [max(sorted(v)[k] for v in ends.values()) for k in range(n)]
    print(f"run {ri}: " + " ".join(f"{(m - t0) / 1350:.1f}" for m in med))
    print(f"   max: " + " ".join(f"{(m - t0) / 1350:.1f}" for m in mx))
