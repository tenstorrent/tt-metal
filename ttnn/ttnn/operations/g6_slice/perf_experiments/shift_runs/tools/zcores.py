"""zcores.py <profile_log_device.csv> <zone> [risc]: per-core duration (cycles) of one zone, median over launches 2..N,
plus the zone's start offset from the earliest kernel start of that launch. Prints distribution."""
import csv, sys, statistics, collections

path, zone = sys.argv[1], sys.argv[2]
risc_f = sys.argv[3] if len(sys.argv) > 3 else None
rows = list(csv.reader(open(path).read().splitlines()[1:]))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
starts, dur, st = {}, collections.defaultdict(dict), collections.defaultdict(dict)
k0 = collections.defaultdict(lambda: 1 << 62)
for r in rows[1:]:
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc, z, run = r[ix["RISC processor type"]].strip(), r[ix["zone name"]].strip(), int(r[ix["run host ID"]])
    t, typ = int(r[ix["time[cycles since reset]"]]), r[ix["type"]].strip()
    if z.endswith("-KERNEL") and typ == "ZONE_START":
        k0[run] = min(k0[run], t)
    if z != zone or (risc_f and risc != risc_f):
        continue
    key = (core, risc, run)
    if typ == "ZONE_START":
        starts[key] = t
    elif key in starts:
        s = starts.pop(key)
        dur[(core, risc)][run] = dur[(core, risc)].get(run, 0) + t - s
        st[(core, risc)].setdefault(run, s)
runs = sorted({r for d in dur.values() for r in d})[1:]
per = {}
for k, d in dur.items():
    v = [d[r] for r in runs if r in d]
    o = [st[k][r] - k0[r] for r in runs if r in st[k]]
    if v:
        per[k] = (statistics.median(v), statistics.median(o))
vals = sorted(per.items(), key=lambda kv: kv[1][0])
print(f"cores={len(vals)} min={vals[0]} med={vals[len(vals)//2]} max={vals[-1]}")
for k, v in vals[-8:]:
    print("slow", k, v)
for k, v in vals[:4]:
    print("fast", k, v)
