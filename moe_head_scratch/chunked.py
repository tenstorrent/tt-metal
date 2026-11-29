"""Per-occurrence (chunk) phase times of moe_head on the slowest chip: median start, median end, max end (us)."""
import csv, sys, collections, statistics as st

M = 1350.0
ZONES = {
    "SE-RTRMM": "TRISC_0",
    "SE-GU": "TRISC_0",
    "SE-DEFFIN": "TRISC_0",
    "SE-DOWNRS": "TRISC_0",
    "SE-PREP": "TRISC_0",
    "SE-RLWAIT": "NCRISC",
    "SE-RTOPK": "TRISC_0",
    "SE-RPLAN": "BRISC",
    "SE-HAND": "BRISC",
    "SE-HXR": "BRISC",
}
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
headruns = set()
for r in rd:
    z = r["zone name"]
    if z in ZONES or z.endswith("-KERNEL"):
        rows[r["run host ID"]].append(r)
    if z == "SE-GU":
        headruns.add(r["run host ID"])
run = max(headruns, key=int)
R = rows[run]
span = {}
for r in R:
    if r["zone name"].endswith("-KERNEL"):
        c = r["PCIe slot"]
        t = int(r["time[cycles since reset]"])
        a, b = span.get(c, (t, t))
        span[c] = (min(a, t), max(b, t))
chip = max(span, key=lambda c: span[c][1] - span[c][0])
t0 = span[chip][0]
print(
    f"head span per chip: "
    + " ".join(f"{(b-a)/M:.0f}" for a, b in sorted(span.values(), key=lambda v: v[1] - v[0]))
    + f" | chip {chip}"
)
occ = collections.defaultdict(list)
open_ = {}
for r in sorted(
    (
        r
        for r in R
        if r["PCIe slot"] == chip and r["zone name"] in ZONES and r["RISC processor type"] == ZONES[r["zone name"]]
    ),
    key=lambda r: int(r["time[cycles since reset]"]),
):
    k = (r["core_x"], r["core_y"], r["zone name"])
    t = (int(r["time[cycles since reset]"]) - t0) / M
    if r["type"] == "ZONE_START":
        open_[k] = t
    elif k in open_:
        occ[k].append((open_.pop(k), t))
by = collections.defaultdict(lambda: collections.defaultdict(list))
for (x, y, z), v in occ.items():
    for i, iv in enumerate(v):
        by[z][i].append(iv)
lines = []
for z, d in by.items():
    for i, v in d.items():
        lines.append(
            (
                st.median(a for a, b in v),
                f"{z:10s}#{i} cores {len(v):3d}: start {st.median(a for a, b in v):5.0f}  end med {st.median(b for a, b in v):5.0f} max {max(b for a, b in v):5.0f}  dur med {st.median(b-a for a, b in v):5.1f}",
            )
        )
for _, l in sorted(lines):
    print(l)
