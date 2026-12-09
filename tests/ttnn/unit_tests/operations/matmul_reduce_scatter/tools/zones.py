"""Summarize MaybeDeviceZoneScope zones from generated/profiler/.logs/profile_log_device.csv (last run per device).
Per zone: start / end (us after the program's first marker on that chip), min / max duration over cores."""
import csv, sys, collections

path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
FREQ = 1.35e3  # cycles per us (Blackhole AICLK 1350 MHz), overridden by the header
rows = []
with open(path) as f:
    first = f.readline()
    if "Chip Frequency" in first or "MHz" in first:
        import re

        m = re.search(r"(\d+)", first.split("Frequency")[-1]) if "Frequency" in first else None
        if m:
            FREQ = float(m.group(1))
    r = csv.reader(f)
    hdr = [h.strip() for h in next(r)]
    for row in r:
        rows.append(dict(zip(hdr, [x.strip() for x in row])))
key_dev = next(k for k in hdr if "PCIe" in k or "device" in k.lower())
runk = next((k for k in hdr if "run host ID" in k or k == "run ID"), None)
by = collections.defaultdict(list)
for d in rows:
    by[(d[key_dev], d.get(runk, "0"))].append(d)
last = {}
for (dev, run), lst in by.items():
    if dev not in last or int(run) > int(last[dev][0]):
        last[dev] = (run, lst)
for dev, (run, lst) in sorted(last.items()):
    t0 = min(int(d["time[cycles since reset]"]) for d in lst)
    starts = {}
    zones = collections.defaultdict(list)
    for d in lst:
        z = d.get("zone name", "")
        if not z or z.startswith(("BRISC-", "NCRISC-", "TRISC-", "ERISC")):
            continue
        k = (d["core_x"], d["core_y"], d["RISC processor type"], z)
        t = int(d["time[cycles since reset]"])
        if d["type"] == "ZONE_START":
            starts[k] = t
        elif d["type"] == "ZONE_END" and k in starts:
            zones[z].append(((starts[k] - t0) / FREQ, (t - t0) / FREQ, (d["core_x"], d["core_y"])))
    print(f"device {dev} run {run}  (freq {FREQ} MHz)")
    for z, v in sorted(zones.items(), key=lambda kv: min(x[0] for x in kv[1])):
        durs = [e - s for s, e, _ in v]
        print(
            f"  {z:16s} n={len(v):3d} start {min(s for s,_,_ in v):8.1f}..{max(s for s,_,_ in v):8.1f}  end {min(e for _,e,_ in v):8.1f}..{max(e for _,e,_ in v):8.1f}  dur {min(durs):8.1f}..{max(durs):8.1f}"
        )
