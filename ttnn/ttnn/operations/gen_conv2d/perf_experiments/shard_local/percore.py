"""Per-core table of selected zones (us)."""
import csv, sys, collections

f = sys.argv[2] if len(sys.argv) > 2 else "generated/profiler/.logs/profile_log_device.csv"
zones = sys.argv[1].split(",")
with open(f) as fh:
    hdr = fh.readline()
    freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.reader(fh))
ix = {c.strip(): i for i, c in enumerate(rows[0])}
op = {}
tot = collections.defaultdict(float)
first = {}
for r in rows[1:]:
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc = r[ix["RISC processor type"]].strip()
    z = r[ix["zone name"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    ty = r[ix["type"]].strip()
    k = (core, risc, z)
    if ty == "ZONE_START":
        op.setdefault(k, []).append(t)
    elif ty == "ZONE_END" and op.get(k):
        s = op[k].pop()
        tot[(core, z)] += (t - s) / freq
cores = sorted({c for c, _ in tot})
print("core   " + " ".join(f"{z[:16]:>16s}" for z in zones))
lst = sorted(cores, key=lambda c: -tot.get((c, zones[0]), 0))
for c in lst:
    print(f"{str(c):8s}" + " ".join(f"{tot.get((c, z), 0):16.1f}" for z in zones))
