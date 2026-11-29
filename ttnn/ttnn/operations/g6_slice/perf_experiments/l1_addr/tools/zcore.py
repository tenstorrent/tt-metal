"""zcore.py <csv> <zone> [risc]: per core, the zone's duration (ns) in each launch 2..N, sorted by median; top/bottom 8,
plus per launch: which core is slowest. Also op span per launch (first FW start -> last FW end, ns)."""
import csv, sys, statistics, collections

lines = open(sys.argv[1]).read().splitlines()[1:]
zone = sys.argv[2]
risc_f = sys.argv[3] if len(sys.argv) > 3 else None
rows = list(csv.reader(lines))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
starts = {}
d = collections.defaultdict(dict)
span = collections.defaultdict(lambda: [1 << 62, 0])
for r in rows[1:]:
    cx, cy, risc, z, run = (
        r[ix[k]].strip() for k in ("core_x", "core_y", "RISC processor type", "zone name", "run host ID")
    )
    t = int(r[ix["time[cycles since reset]"]])
    typ = r[ix["type"]].strip()
    key = (cx, cy, risc, z, run)
    if typ == "ZONE_START":
        starts[key] = t
        if z.endswith("-FW"):
            span[run][0] = min(span[run][0], t)
    elif typ == "ZONE_END" and key in starts:
        if z.endswith("-FW"):
            span[run][1] = max(span[run][1], t)
        if z == zone and (risc_f is None or risc == risc_f):
            d[(int(cx), int(cy))][run] = d[(int(cx), int(cy))].get(run, 0) + t - starts[key]
        starts.pop(key)
runs = sorted({r for v in d.values() for r in v}, key=int)[1:]
med = {c: statistics.median([v.get(r, 0) for r in runs]) / 1.35 for c, v in d.items()}
order = sorted(med, key=med.get)
fmt = lambda c: f"{c}: med={med[c]:6.0f} " + " ".join(f"{d[c].get(r,0)/1.35:5.0f}" for r in runs)
print("fastest:")
[print(" ", fmt(c)) for c in order[:5]]
print("slowest:")
[print(" ", fmt(c)) for c in order[-10:]]
for r in runs:
    worst = max(d, key=lambda c: d[c].get(r, 0))
    print(f"launch {r}: span={(span[r][1]-span[r][0])/1.35:6.0f} ns  slowest {zone}={worst} {d[worst][r]/1.35:6.0f}")
