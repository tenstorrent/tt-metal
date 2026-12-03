"""Host-only: per-run walk / epilogue zone split from a copied profile_log_device.csv.
Prints, per run host ID (call order) and kernel source (op vs variant): cmp_matmul (walk) p50/max and cmp_epilogue
(tail) min/p50/max in us, over TRISC_0 of every core."""
import csv
import sys
from collections import defaultdict
from statistics import median

FREQ = 1350.0
open_, dur, src = {}, defaultdict(lambda: defaultdict(list)), {}
with open(sys.argv[1]) as f:
    next(f)
    rd = csv.reader(f)
    next(rd)
    for row in rd:
        if len(row) < 14 or row[3].strip() != "TRISC_0":
            continue
        zone, typ, run = row[10].strip(), row[11].strip(), row[7].strip()
        if zone not in ("cmp_matmul", "cmp_epilogue"):
            continue
        key = (row[1], row[2], run, zone)
        t = int(row[5])
        if typ == "ZONE_START":
            open_[key] = t
        elif key in open_:
            dur[run][zone].append((t - open_.pop(key)) / FREQ)
            src[run] = (
                "variant"
                if "residual_whole_block" in row[13]
                else ("op" if "perf_experiments" not in row[13] else "other")
            )
for run in sorted(dur, key=int):
    w, e = sorted(dur[run]["cmp_matmul"]), sorted(dur[run]["cmp_epilogue"])
    print(
        f"ZONES run={run} {src[run]} cores={len(w)} walk p50={median(w):.1f} max={w[-1]:.1f} "
        f"tail min={e[0]:.1f} p50={median(e):.1f} max={e[-1]:.1f}"
    )
