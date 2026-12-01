"""gt_zones.py DEVICE_LOG: per run, per core: last read-block end (PERM-RD-LOAD-BLOCK), WR-LAST-GROUP start/end,
FINAL-BARRIER end, kernel ends; prints medians and the slowest cores (cycles after the run's first kernel start)."""
import csv
import statistics
import sys
from collections import defaultdict

ev = defaultdict(lambda: defaultdict(list))  # (run, core) -> zone -> [(type, t)]
t0 = defaultdict(lambda: float("inf"))
with open(sys.argv[1]) as f:
    next(f)
    for r in csv.DictReader(f, skipinitialspace=True):
        run = int(r["run host ID"])
        core = (int(r["core_x"]), int(r["core_y"]))
        t = int(r["time[cycles since reset]"])
        z = r["zone name"]
        ev[(run, core)][z].append((r["type"], t))
        if z.endswith("-KERNEL") and r["type"] == "ZONE_START":
            t0[run] = min(t0[run], t)
runs = sorted({k[0] for k in ev})
for run in runs:
    rows = []
    for (rr, core), zs in ev.items():
        if rr != run:
            continue
        b = t0[run]

        def last_end(z):
            e = [t for ty, t in zs.get(z, []) if ty == "ZONE_END"]
            return max(e) - b if e else None

        def last_start(z):
            e = [t for ty, t in zs.get(z, []) if ty == "ZONE_START"]
            return max(e) - b if e else None

        rd = last_end("PERM-RD-LOAD-BLOCK")
        wg = last_start("PERM-WR-LAST-GROUP")
        fb = last_end("PERM-WR-FINAL-BARRIER")
        fbs = last_start("PERM-WR-FINAL-BARRIER")
        br = last_end("BRISC-KERNEL")
        nc = last_end("NCRISC-KERNEL")
        if None in (rd, wg, br, nc):
            continue
        rows.append((br, core, rd, wg, fbs, fb, nc))
    if not rows:
        continue
    rows.sort()
    med = lambda i: statistics.median(r[i] for r in rows)
    print(
        f"run {run}: cores={len(rows)} med: read_end={med(2):.0f} last_group_start-read_end={statistics.median(r[3]-r[2] for r in rows):.0f} "
        f"barrier={statistics.median(r[5]-r[4] for r in rows):.0f} br_end-read_end={statistics.median(r[0]-r[2] for r in rows):.0f} br_end={med(0):.0f}"
    )
    for br, core, rd, wg, fbs, fb, nc in rows[-3:]:
        print(
            f"   slow core {core}: read_end={rd} gather_tail={wg-rd} write_issue={fbs-wg} barrier={fb-fbs} br_end={br}"
        )

# Per-zone last-instance duration medians (and last-instance start relative to read end).
print("--- last-instance zone durations (median over cores) ---")
for run in runs:
    acc = defaultdict(list)
    for (rr, core), zs in ev.items():
        if rr != run:
            continue
        rd = [t for ty, t in zs.get("PERM-RD-LOAD-BLOCK", []) if ty == "ZONE_END"]
        if not rd:
            continue
        rd = max(rd)
        for z, lst in zs.items():
            st = [t for ty, t in lst if ty == "ZONE_START"]
            en = [t for ty, t in lst if ty == "ZONE_END"]
            if st and en and z.startswith(("GT-", "PERM-WR")):
                acc[z].append((max(en) - max(st), max(st) - rd))
    print(
        f"run {run}: "
        + "  ".join(
            f"{z}: dur={statistics.median(d for d, _ in v):.0f} start-rd={statistics.median(s for _, s in v):.0f}"
            for z, v in sorted(acc.items())
        )
    )
