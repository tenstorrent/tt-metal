"""Per-op / per-zone breakdown from the newest Tracy run.

usage: python zones.py [report_dir] [--ids id1,id2,...] [--zones]
Prints per op: DEVICE KERNEL DURATION [ns], core count, and (with --zones) for every user zone x RISC the
median / max over cores of its per-core summed duration (ns at the logged CHIP_FREQ).
"""
import csv, glob, os, statistics, sys
from collections import defaultdict

root = os.path.dirname(os.path.abspath(__file__))
tt = root.split("/ttnn/ttnn/operations")[0]
args = sys.argv[1:]
show_zones = "--zones" in args
args = [a for a in args if a != "--zones"]
ids = None
if "--ids" in args:
    i = args.index("--ids")
    ids = args[i + 1].split(",")
    del args[i : i + 2]
rep = args[0] if args else sorted(glob.glob(f"{tt}/generated/profiler/reports/*/"))[-1]
opcsv = glob.glob(os.path.join(rep, "ops_perf_results_*.csv"))[0]
rows = list(csv.DictReader(open(opcsv)))
rows = [r for r in rows if "GenericOp" in r["OP CODE"]]
dev = os.path.join(rep, "profile_log_device.csv")
if not os.path.exists(dev):
    dev = f"{tt}/generated/profiler/.logs/profile_log_device.csv"
zones = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))  # op -> (zone,risc) -> core -> cycles
if show_zones:
    with open(dev) as f:
        hdr = f.readline()
        freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rd = csv.reader(f)
        next(rd)
        starts = {}
        for r in rd:
            core = (r[1].strip(), r[2].strip())
            risc = r[3].strip()
            op = r[7].strip()
            name = r[10].strip()
            typ = r[11].strip()
            t = int(r[5])
            key = (op, core, risc, name)
            if typ == "ZONE_START":
                starts[key] = t
            elif typ == "ZONE_END" and key in starts:
                zones[op][(name, risc)][core] += t - starts.pop(key)
for k, r in enumerate(rows):
    label = ids[k] if ids and k < len(ids) else str(k)
    gcc = r["GLOBAL CALL COUNT"].strip()
    print(f"{label:48s} kernel_ns={r['DEVICE KERNEL DURATION [ns]']:>7s} cores={r['CORE COUNT']}")
    if show_zones:
        z = zones.get(gcc, {})
        for (name, risc), per in sorted(z.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            if name.endswith("-FW"):
                continue
            v = sorted(c / freq * 1000 for c in per.values())
            print(
                f"    {risc:7s} {name:22s} n={len(v):3d} p50={statistics.median(v):8.0f} max={v[-1]:8.0f} min={v[0]:8.0f}"
            )
