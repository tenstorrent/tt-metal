import csv, sys, collections

M = 1350.0
zone = sys.argv[2]
risc = sys.argv[3] if len(sys.argv) > 3 else "TRISC_0"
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
chip = sys.argv[4] if len(sys.argv) > 4 else max(span, key=lambda c: span[c][1] - span[c][0])
t0 = span[chip][0]
s = {}
end = {}
beg = {}
for r in R:
    if r["PCIe slot"] != chip or r["zone name"] != zone or r["RISC processor type"] != risc:
        continue
    k = (int(r["core_x"]), int(r["core_y"]))
    t = (int(r["time[cycles since reset]"]) - t0) / M
    if r["type"] == "ZONE_START":
        beg.setdefault(k, t)
    else:
        end[k] = t
xs = sorted({k[0] for k in end})
ys = sorted({k[1] for k in end})
print(f"chip {chip} {zone} {risc}: start..end per core (us), rows y, columns x {xs}")
for y in ys:
    print(f"y{y:2d} " + " ".join(f"{beg[(x,y)]:3.0f}-{end[(x,y)]:3.0f}" if (x, y) in end else "   -   " for x in xs))
