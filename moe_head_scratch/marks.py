import csv, sys, collections

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
headruns = set()
for r in rd:
    z = r["zone name"]
    if z in ("SE-XRDY", "SE-PORT", "SE-GU") or z.endswith("-KERNEL"):
        rows[r["run host ID"]].append(r)
    if z == "SE-GU":
        headruns.add(r["run host ID"])
run = max(headruns, key=int)
R = rows[run]
t0 = {}
for r in R:
    if r["zone name"].endswith("-KERNEL"):
        c = r["PCIe slot"]
        t = int(r["time[cycles since reset]"])
        t0[c] = min(t0.get(c, t), t)
xr = collections.defaultdict(list)
port = collections.defaultdict(list)
for r in R:
    c = r["PCIe slot"]
    t = (int(r["time[cycles since reset]"]) - t0[c]) / M
    if r["zone name"] == "SE-XRDY":
        xr[c].append((t, int(r["data"])))
    if r["zone name"] == "SE-PORT":
        port[(c, r["core_x"], r["core_y"])].append((t, int(r["data"])))
last = {c: max(t for t, _ in v) for c, v in xr.items()}
print("x segments ready (us from head start), per chip: last", " ".join(f"{v:.0f}" for v in sorted(last.values())))
c = max(last, key=last.get)
print(f"chip {c}: " + " ".join(f"{d}@{t:.0f}" for t, d in sorted(xr[c])))
for k, v in sorted(port.items()):
    if k[0] == c:
        print("  port", k[1:], " ".join(f"{d}@{t:.0f}" for t, d in sorted(v)))
