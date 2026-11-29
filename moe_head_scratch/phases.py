"""moe_head phase timeline from a device profile CSV: last run of the program with SE-GU zones, slowest chip."""
import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
headruns = set()
for r in rd:
    rows[r["run host ID"]].append(r)
    if r["zone name"] == "SE-GU":
        headruns.add(r["run host ID"])
run = max(headruns, key=int)
R = rows[run]
span = {}
for chip in {r["PCIe slot"] for r in R}:
    ts = [
        int(r["time[cycles since reset]"]) for r in R if r["PCIe slot"] == chip and r["zone name"].endswith("-KERNEL")
    ]
    span[chip] = (min(ts), max(ts))
chip = max(span, key=lambda c: span[c][1] - span[c][0])
print(
    f"run {run}: head kernel span per chip us: "
    + " ".join(f"{(b-a)/M:.0f}" for a, b in sorted(span.values()))
    + f" | slowest chip {chip}"
)
t0 = span[chip][0]
st_ = {}
iv = collections.defaultdict(list)
for r in R:
    if r["PCIe slot"] != chip:
        continue
    k = (r["core_x"], r["core_y"], r["RISC processor type"], r["zone name"])
    t = int(r["time[cycles since reset]"])
    if r["type"] == "ZONE_START":
        st_[k] = t
    elif r["type"] == "ZONE_END" and k in st_:
        a = st_.pop(k)
        iv[(r["zone name"], r["RISC processor type"])].append((k[0], k[1], (a - t0) / M, (t - t0) / M))
print(f"{'zone':12s} {'risc':8s} {'cores':>5s} {'n':>5s} | start min/med  | end med/max   | per-core busy med/max")
for (z, risc), v in sorted(iv.items(), key=lambda kv: st.median(x[2] for x in kv[1])):
    if z.endswith("-FW"):
        continue
    cores = collections.defaultdict(float)
    for x, y, a, b in v:
        cores[(x, y)] += b - a
    starts = [a for *_, a, b in v]
    ends = [b for *_, a, b in v]
    first = collections.defaultdict(lambda: 1e9)
    last = collections.defaultdict(float)
    for x, y, a, b in v:
        first[(x, y)] = min(first[(x, y)], a)
        last[(x, y)] = max(last[(x, y)], b)
    print(
        f"{z:12s} {risc:8s} {len(cores):5d} {len(v):5d} | {min(starts):6.0f} {st.median(first.values()):6.0f} | {st.median(last.values()):6.0f} {max(ends):6.0f} | {st.median(cores.values()):6.1f} {max(cores.values()):6.1f}"
    )
