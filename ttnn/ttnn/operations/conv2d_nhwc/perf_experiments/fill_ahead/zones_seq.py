"""Per-occurrence zone durations (median over cores) + start offsets relative to kernel start.
usage: python3 zones_seq.py [profile_log_device.csv] [risc_filter]"""
import csv, sys, collections, statistics

path = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "-" else "generated/profiler/.logs/profile_log_device.csv"
rf = sys.argv[2] if len(sys.argv) > 2 else None
f = open(path)
first = f.readline()
freq = 1350.0
if "CHIP_FREQ" in first:
    freq = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
rows = list(csv.reader(f))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
ev = collections.defaultdict(list)
for r in rows[1:]:
    core = (r[ix["core_x"]].strip(), r[ix["core_y"]].strip())
    risc = r[ix["RISC processor type"]].strip()
    ev[(core, risc)].append((int(r[ix["time[cycles since reset]"]]), r[ix["type"]].strip(), r[ix["zone name"]].strip()))
t0core = {}
for (core, risc), L in ev.items():
    for t, typ, name in L:
        if name.endswith("-FW") and typ == "ZONE_START":
            t0core[core] = min(t0core.get(core, t), t)
occ = collections.defaultdict(lambda: collections.defaultdict(list))  # (risc,name) -> k -> [(start,dur)]
for (core, risc), L in ev.items():
    if rf and rf not in risc:
        continue
    L.sort()
    st = collections.defaultdict(list)
    k = collections.Counter()
    for t, typ, name in L:
        if typ == "ZONE_START":
            st[name].append(t)
        elif typ == "ZONE_END" and st[name]:
            s = st[name].pop()
            occ[(risc, name)][k[name]].append(((s - t0core.get(core, s)) / freq, (t - s) / freq))
            k[name] += 1
for (risc, name), d in sorted(occ.items()):
    if name.endswith("-FW") or name.endswith("-KERNEL"):
        continue
    parts = [
        f"#{k}:@{statistics.median([a for a,_ in v]):.1f}+{statistics.median([b for _,b in v]):.2f}"
        for k, v in sorted(d.items())
    ]
    print(f"{risc:8s} {name:24s} " + " ".join(parts))
