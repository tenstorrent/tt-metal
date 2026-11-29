"""zdist.py <profile_log_device.csv>: per (RISC, zone): across cores, min / median / max duration (ns @1350 MHz),
median over launches 2..N. Also the per-zone total count per core (executions)."""
import csv, sys, statistics, collections

lines = open(sys.argv[1]).read().splitlines()[1:]
rows = list(csv.reader(lines))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
starts = {}
dur = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(int)))
for r in rows[1:]:
    key = (
        r[ix["core_x"]].strip(),
        r[ix["core_y"]].strip(),
        r[ix["RISC processor type"]].strip(),
        r[ix["zone name"]].strip(),
        r[ix["run host ID"]].strip(),
    )
    t = int(r[ix["time[cycles since reset]"]])
    typ = r[ix["type"]].strip()
    if typ == "ZONE_START":
        starts[key] = t
    elif typ == "ZONE_END" and key in starts:
        dur[(key[2], key[3])][key[4]][(key[0], key[1])] += t - starts.pop(key)
for (risc, zone), runs in sorted(dur.items()):
    ids = sorted(runs, key=int)[1:]
    if not ids:
        continue
    mins, meds, maxs = [], [], []
    for i in ids:
        v = sorted(runs[i].values())
        mins.append(v[0])
        meds.append(statistics.median(v))
        maxs.append(v[-1])
    f = lambda a: statistics.median(a) / 1.35
    print(
        f"{risc:8s} {zone:22s} min={f(mins):7.0f} med={f(meds):7.0f} max={f(maxs):7.0f} ns  cores={len(runs[ids[0]])} launches={len(ids)}"
    )
