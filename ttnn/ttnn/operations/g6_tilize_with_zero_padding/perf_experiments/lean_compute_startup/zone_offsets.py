"""Per-TRISC start-up timeline from profile_log_device.csv (zones build: G6_DEVICE_ZONES=1).
For each launch after the first, per core: cycles from the earliest TRISC kernel start to each
TRISC's compute_startup end and compute_tilize start, and each TRISC kernel end. Prints medians."""
import csv, sys, statistics as st
from collections import defaultdict

rows = list(csv.reader(open(sys.argv[1])))[2:]
ev = defaultdict(dict)  # (run, core) -> {(risc, zone, type): t}
for r in rows:
    run, core, risc, t, zone, typ = int(r[7]), (r[1], r[2]), r[3].strip(), int(r[5]), r[10].strip(), r[11].strip()
    ev[(run, core)].setdefault((risc, zone, typ), t)
    if typ == "ZONE_END":
        ev[(run, core)][(risc, zone, typ)] = t
runs = sorted({k[0] for k in ev})[1:]
cols = defaultdict(list)
for (run, core), d in ev.items():
    if run not in runs:
        continue
    t0 = min(d[(r, "TRISC-KERNEL", "ZONE_START")] for r in ("TRISC_0", "TRISC_1", "TRISC_2"))
    for r in ("TRISC_0", "TRISC_1", "TRISC_2"):
        for key, name in (
            ((r, "compute_startup", "ZONE_END"), "startup_end"),
            ((r, "compute_tilize", "ZONE_START"), "tilize_start"),
            ((r, "TRISC-KERNEL", "ZONE_END"), "kernel_end"),
        ):
            if key in d:
                cols[(r, name)].append(d[key] - t0)
    if ("BRISC", "BRISC-KERNEL", "ZONE_END") in d:
        cols[("BRISC", "kernel_end")].append(d[("BRISC", "BRISC-KERNEL", "ZONE_END")] - t0)
for k in sorted(cols):
    print(f"{k[0]:7s} {k[1]:13s} median {st.median(cols[k]):7.0f} cyc  (n={len(cols[k])})")
