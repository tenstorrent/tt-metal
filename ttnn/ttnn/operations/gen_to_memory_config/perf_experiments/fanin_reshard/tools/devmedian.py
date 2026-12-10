#!/usr/bin/env python3
"""devmedian.py profile_log_device.csv [N=12]: per launch (run host ID) the kernel span = last *-KERNEL zone end minus
first *-KERNEL zone start over all cores (the DEVICE KERNEL DURATION definition), in ns at the csv's chip frequency;
prints the median of the last N launches without the first."""
import collections, re, statistics, sys

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
with open(path) as f:
    first = f.readline()
    m = re.search(r"CHIP_FREQ\[MHz\]:\s*(\d+)", first)
    mhz = int(m.group(1)) if m else 1350
    header = [h.strip() for h in f.readline().split(",")]
    ix = {h: i for i, h in enumerate(header)}
    lo, hi = {}, {}
    for line in f:
        r = line.split(",")
        name = r[ix["zone name"]].strip()
        if not name.endswith("-KERNEL"):
            continue
        run = int(r[ix["run host ID"]])
        t = int(r[ix["time[cycles since reset]"]])
        if r[ix["type"]].strip() == "ZONE_START":
            lo[run] = min(lo.get(run, t), t)
        else:
            hi[run] = max(hi.get(run, t), t)
runs = sorted(lo)[-n:]
ns = [(hi[r] - lo[r]) * 1000.0 / mhz for r in runs]
print(
    f"launches={len(ns)} mhz={mhz} median_2_to_{n}={statistics.median(ns[1:]):.0f} first={ns[0]:.0f} min={min(ns[1:]):.0f} max={max(ns[1:]):.0f}"
)
