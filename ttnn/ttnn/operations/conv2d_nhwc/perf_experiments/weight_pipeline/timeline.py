"""Per-core zone timeline (us from the earliest kernel start) for the LAST program in a device profile log.

usage: timeline.py profile_log_device.csv [core_x,core_y ...]   (default: injector-ish first core + median core)
Also prints, per zone name, the p50/max over cores of zone END time (when each stage finishes)."""
import collections, csv, statistics, sys

path = sys.argv[1]
f = open(path)
first = f.readline()
freq = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0]) if "CHIP_FREQ" in first else 1350.0
rows = list(csv.reader(f))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
rows = rows[1:]
# keep only the last run (run host ID)
rid = ix.get("run host ID")
if rid is not None:
    last = max(int(r[rid]) for r in rows)
    rows = [r for r in rows if int(r[rid]) == last]
t0 = min(int(r[ix["time[cycles since reset]"]]) for r in rows if r[ix["zone name"]].strip().endswith("KERNEL"))
starts = {}
zones = collections.defaultdict(list)  # core -> [(risc, name, s, e)]
for r in rows:
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc = r[ix["RISC processor type"]].strip()
    name = r[ix["zone name"]].strip()
    typ = r[ix["type"]].strip()
    t = (int(r[ix["time[cycles since reset]"]]) - t0) / freq
    key = (core, risc, name)
    if typ == "ZONE_START":
        starts.setdefault(key, []).append(t)
    elif typ == "ZONE_END" and starts.get(key):
        zones[core].append((risc, name, starts[key].pop(), t))
ends = collections.defaultdict(list)
for core, zs in zones.items():
    last_end = {}
    for risc, name, s, e in zs:
        last_end[(risc, name)] = max(last_end.get((risc, name), 0), e)
    for k, v in last_end.items():
        ends[k].append(v)
print("last-end per zone over cores (us):")
for (risc, name), v in sorted(ends.items(), key=lambda kv: statistics.median(kv[1])):
    print(f"  {risc:8s} {name:26s} p50={statistics.median(v):7.2f} max={max(v):7.2f} min={min(v):7.2f}")
sel = [tuple(map(int, a.split(","))) for a in sys.argv[2:]]
if not sel:
    ks = sorted(zones)
    sel = [ks[0], ks[len(ks) // 2]]
for core in sel:
    print(f"core {core}:")
    for risc, name, s, e in sorted(zones[core], key=lambda z: z[2]):
        if "FW" in name:
            continue
        print(f"  {risc:8s} {name:26s} {s:7.2f} -> {e:7.2f} ({e - s:6.2f})")
