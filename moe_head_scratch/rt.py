"""Per-round x timestamps (XR-T, chunk 1 rounds 32-63, row 4 of chip 15): per round, each core's reserve and
data-in (2) / send-done (3) times; the owner, round period, and when the owner started vs the last core's data-in of the previous round."""
import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
for r in rd:
    if r["zone name"] == "XR-T" or r["zone name"].endswith("-KERNEL"):
        rows[r["run host ID"]].append(r)
run = max((k for k, v in rows.items() if any(r["zone name"] == "XR-T" for r in v)), key=int)
R = rows[run]
chip = "15"
t0 = min(int(r["time[cycles since reset]"]) for r in R if r["PCIe slot"] == chip and r["zone name"].endswith("-KERNEL"))
ev = collections.defaultdict(dict)
for r in R:
    if r["zone name"] != "XR-T" or r["PCIe slot"] != chip:
        continue
    d = int(r["data"])
    i, k = d >> 8, d & 255
    t = (int(r["time[cycles since reset]"]) - t0) / M
    ev[i][(r["core_x"], k)] = t
prev_done = None
for i in sorted(ev):
    e = ev[i]
    owner = [x for (x, k) in e if k == 3]
    done = [t for (x, k), t in e.items() if k in (2, 3)]
    rsv = [t for (x, k), t in e.items() if k == 1]
    ostart = e.get((owner[0], 1)) if owner else None
    print(
        f"round {i:3d} owner x={owner[0] if owner else '?':>3s} | reserve {min(rsv):7.2f}..{max(rsv):7.2f} | "
        f"data in {min(done):7.2f}..{max(done):7.2f} | owner reserved {ostart:7.2f} send done {e[(owner[0],3)]:7.2f}"
        + (f" | period {max(done)-prev_done:5.2f}" if prev_done else "")
    )
    prev_done = max(done)
