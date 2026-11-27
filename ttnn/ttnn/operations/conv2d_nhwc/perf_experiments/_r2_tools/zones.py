import csv, sys, collections, statistics

path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
f = open(path)
first = f.readline()
freq = 1350.0
if "CHIP_FREQ" in first:
    try:
        freq = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    except Exception:
        pass
rows = list(csv.reader(f))
hdr = [h.strip() for h in rows[0]]
rows = rows[1:]
ix = {h: i for i, h in enumerate(hdr)}
starts = {}
tot = collections.defaultdict(lambda: collections.defaultdict(int))
cnt = collections.defaultdict(lambda: collections.defaultdict(int))
markers = collections.Counter()
for r in rows:
    core = (r[ix["core_x"]].strip(), r[ix["core_y"]].strip())
    risc = r[ix["RISC processor type"]].strip()
    name = r[ix["zone name"]].strip()
    typ = r[ix["type"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    run = r[ix["run host ID"]].strip() if "run host ID" in ix else ""
    markers[(core, risc)] += 1
    key = (core, risc, name)
    if typ == "ZONE_START":
        starts.setdefault(key, []).append(t)
    elif typ == "ZONE_END" and starts.get(key):
        t0 = starts[key].pop()
        tot[(risc, name)][core] += t - t0
        cnt[(risc, name)][core] += 1
print(f"freq {freq} MHz; max markers per (core,risc) {max(markers.values())}")
for (risc, name), d in sorted(tot.items()):
    v = list(d.values())
    c = list(cnt[(risc, name)].values())
    print(
        f"{risc:8s} {name:28s} cores={len(v):4d} n/core={statistics.median(c):5.0f}  max={max(v)/freq:9.2f}us p50={statistics.median(v)/freq:9.2f}us"
    )
