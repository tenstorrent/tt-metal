"""Per-run, per-worker-core zone timeline from generated/profiler/.logs/profile_log_device.csv.
usage: wt_zones.py [csv] [--runs i,j] [--dev N] [--detail]
Prints per (device, run index) the span (first marker -> last marker, us) and, with --detail, per worker core the
temp zones (tz-*) and permanent zones: first start / last end, and per-item execution intervals."""
import collections, csv, re, sys

args = sys.argv[1:]
path = "generated/profiler/.logs/profile_log_device.csv"
if args and not args[0].startswith("--"):
    path = args.pop(0)
runs_sel = None
dev_sel = None
detail = "--detail" in args
if "--runs" in args:
    runs_sel = [int(x) for x in args[args.index("--runs") + 1].split(",")]
if "--dev" in args:
    dev_sel = args[args.index("--dev") + 1]
FREQ = 1350.0
with open(path) as f:
    first = f.readline()
    m = re.search(r"Frequency[^0-9]*(\d+)", first)
    if m:
        FREQ = float(m.group(1))
    r = csv.reader(f)
    hdr = [h.strip() for h in next(r)]
    rows = [dict(zip(hdr, [x.strip() for x in row])) for row in r]
key_dev = next(k for k in hdr if "PCIe" in k or "device" in k.lower())
runk = next((k for k in hdr if "run host ID" in k or k == "run ID"), None)
by = collections.defaultdict(list)
for d in rows:
    by[(d[key_dev], int(d.get(runk, "0")))].append(d)
devs = sorted({k[0] for k in by})
for dev in devs:
    if dev_sel is not None and dev != dev_sel:
        continue
    runs = sorted(k[1] for k in by if k[0] == dev)
    for ri, run in enumerate(runs):
        if runs_sel is not None and ri not in runs_sel:
            continue
        lst = by[(dev, run)]
        ts = [int(d["time[cycles since reset]"]) for d in lst]
        t0 = min(ts)
        starts, zones = {}, collections.defaultdict(list)
        maxx = max(int(d["core_x"]) for d in lst)
        for d in lst:
            z = d.get("zone name", "")
            if not z or z.startswith(("BRISC-", "NCRISC-", "TRISC-", "ERISC")):
                continue
            k = (int(d["core_x"]), int(d["core_y"]), d["RISC processor type"], z)
            t = int(d["time[cycles since reset]"])
            if d["type"] == "ZONE_START":
                starts[k] = t
            elif d["type"] == "ZONE_END" and k in starts:
                zones[k].append(((starts[k] - t0) / FREQ, (t - t0) / FREQ))
        perm = collections.defaultdict(lambda: [1e18, 0])
        for (x, y, rv, z), v in zones.items():
            if z.startswith("tz-"):
                continue
            perm[z][0] = min(perm[z][0], min(s for s, _ in v))
            perm[z][1] = max(perm[z][1], max(e for _, e in v))
        print(
            f"dev {dev} run#{ri} (id {run}) span {(max(ts) - t0) / FREQ:8.1f} us  "
            + "  ".join(f"{z}[{a:.0f}-{b:.0f}]" for z, (a, b) in sorted(perm.items(), key=lambda kv: kv[1][0]))
        )
        if not detail:
            continue
        cores = sorted({(x, y) for (x, y, _, _) in zones if x == maxx})
        for cx, cy in cores:
            print(f"   core ({cx},{cy})")
            for (x, y, rv, z), v in sorted(zones.items(), key=lambda kv: (kv[0][2], kv[1][0][0])):
                if (x, y) != (cx, cy):
                    continue
                if z.startswith("tz-"):
                    iv = " ".join(f"{s:.0f}-{e:.0f}" for s, e in v[:24])
                    tot = sum(e - s for s, e in v)
                    print(f"      {rv:7s} {z:14s} n={len(v):3d} sum={tot:6.1f}  {iv}")
                else:
                    print(f"      {rv:7s} {z:14s} {v[0][0]:.1f}-{v[-1][1]:.1f}")
