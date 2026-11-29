"""Per gate/up step (chunk 0): the two markers come out under one name (SE-STEPW): pairs in time order per core."""
import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
for r in rd:
    z = r["zone name"]
    if (z in ("SE-STEP", "SE-STEPW") and r["RISC processor type"] == "TRISC_0") or z.endswith("-KERNEL"):
        rows[r["run host ID"]].append(r)
run = max((k for k, v in rows.items() if any(r["zone name"].startswith("SE-STEP") for r in v)), key=int)
R = rows[run]
chip = R[0]["PCIe slot"]
t0 = min(int(r["time[cycles since reset]"]) for r in R if r["zone name"].endswith("-KERNEL") and r["PCIe slot"] == chip)
seq = collections.defaultdict(list)
for r in R:
    if r["zone name"].startswith("SE-STEP") and r["PCIe slot"] == chip:
        seq[(r["core_x"], r["core_y"])].append((int(r["time[cycles since reset]"]), int(r["timer_id"]), int(r["data"])))
agg = collections.defaultdict(list)
for core, v in seq.items():
    v.sort()
    for i in range(0, len(v) - 1, 2):
        t, _, d = v[i]
        _, _, w = v[i + 1]
        agg[i // 2].append(((t - t0) / M, d >> 20, (d & 0xFFFFF) / M, w / M))
print(f"chip {chip}; i shard pass step | t med | x wait med/max | W wait med/max   (cores {len(seq)})")
tot = [0, 0]
for i in sorted(agg):
    v = agg[i]
    key = collections.Counter(a[1] for a in v).most_common(1)[0][0]
    sh, ps, stp = key // 1024, (key // 64) % 16, key % 64
    xm, wm = st.median(a[2] for a in v), st.median(a[3] for a in v)
    tot[0] += xm
    tot[1] += wm
    print(
        f"{i:3d} {sh:3d} {ps:3d} {stp:3d} | {st.median(a[0] for a in v):6.1f} | {xm:5.2f} {max(a[2] for a in v):5.2f} | {wm:5.2f} {max(a[3] for a in v):5.2f}"
    )
print("sum of medians: x", round(tot[0], 1), "W", round(tot[1], 1))
