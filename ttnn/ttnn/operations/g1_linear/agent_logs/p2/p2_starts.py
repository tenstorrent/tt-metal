import csv, sys, collections

path = sys.argv[1]
with open(path) as f:
    f.readline()
    rows = list(csv.DictReader(f, skipinitialspace=True))
last = max(int(r["run host ID"]) for r in rows)
rows = [r for r in rows if int(r["run host ID"]) == last]
t0 = min(
    int(r["time[cycles since reset]"]) for r in rows if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
)
st = collections.defaultdict(lambda: 1e9)
en = collections.defaultdict(float)
dur = collections.defaultdict(float)
open_ = {}
for r in sorted(rows, key=lambda r: int(r["time[cycles since reset]"])):
    z = r["zone name"]
    t = (int(r["time[cycles since reset]"]) - t0) / 1350
    c = (r["core_x"], r["core_y"], r["RISC processor type"])
    if r["type"] == "ZONE_START":
        st[z] = min(st[z], t)
        open_[(c, z)] = t
    else:
        en[z] = max(en[z], t)
        if (c, z) in open_:
            dur[z] += t - open_.pop((c, z))
for z in sorted(st, key=lambda z: st[z]):
    print(f"{z:22s} first start {st[z]:6.2f}  last end {en[z]:6.2f}  total dur(all cores) {dur[z]:9.1f}")
