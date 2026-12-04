"""skew_maps.py [results/probe_*.json ...] -> 2-D maps (logical x across, logical y down) of the apparent start, the
clock offset theta and the REAL start, averaged over every probe run, each run referenced to logical core (0, 0)
(theta) / to the chip's earliest core (starts). Writes results/skew_map.json {"theta": {"x,y": cyc}, "real": ...,
"apparent": ...} for placement analysis (cycles). ns at SKEW_PROBE_MHZ (1350)."""
import glob, json, os, statistics, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
files = sys.argv[1:] or sorted(glob.glob(str(HERE / "results" / "probe_hub*.json")))
mhz = float(os.environ.get("SKEW_PROBE_MHZ", "1350"))
acc = {k: defaultdict(list) for k in ("apparent", "theta", "real")}
for f in files:
    for run in json.load(open(f))["runs"]:
        rows = {tuple(r["core"]): r for r in run["rows"]}
        th0 = rows[(0, 0)]["theta"]
        a0 = min(r["apparent"] for r in rows.values())
        r0 = min(r["real"] for r in rows.values())
        for c, r in rows.items():
            acc["apparent"][c].append(r["apparent"] - a0)
            acc["theta"][c].append(r["theta"] - th0)
            acc["real"][c].append(r["real"] - r0)
out = {}
xs = sorted({c[0] for c in acc["real"]})
ys = sorted({c[1] for c in acc["real"]})
for k, d in acc.items():
    out[k] = {f"{c[0]},{c[1]}": statistics.median(v) for c, v in d.items()}
    spread = max(max(v) - min(v) for v in d.values())
    print(
        f"\n{k} (ns, median of {len(next(iter(d.values())))} runs; max per-core run-to-run spread {spread * 1000 / mhz:.0f} ns)"
    )
    print("      " + " ".join(f"L{x:<5d}" for x in xs))
    for y in ys:
        print(f"y{y:<4d} " + " ".join(f"{statistics.median(d[(x, y)]) * 1000 / mhz:6.0f}" for x in xs))
(HERE / "results" / "skew_map.json").write_text(json.dumps({"mhz": mhz, "files": files, **out}, indent=1))
