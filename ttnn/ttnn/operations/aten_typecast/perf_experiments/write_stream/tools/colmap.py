"""colmap.py <tag> [case] [field=brisc] — per-core maps (physical x across, physical y down) of an offset-corrected
end time (ns after the op's earliest corrected start) for every (case, variant) of results/perf_<tag>.json, plus each
core's banks (W = west DRAM column bank, E = east) and per-column max / median."""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

res = Path(__file__).resolve().parent.parent / "results"
d = json.loads((res / f"perf_{sys.argv[1]}.json").read_text())
case_sel = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
field = sys.argv[3] if len(sys.argv) > 3 else "brisc"
for r in d["rows"]:
    if case_sel and r["case"] != case_sel:
        continue
    cores = r["cores"]
    xs = sorted({c["px"] for c in cores})
    ys = sorted({c["py"] for c in cores})
    by = {(c["px"], c["py"]): c for c in cores}
    print(
        f"\n{r['case']} {r['variant']} dkd={r['ns']:.0f} real_go={r['real_go']:.0f} real_run={r['real_run']:.0f} "
        f"[{field}]"
    )
    print("      " + " ".join(f"x{x:<9d}" for x in xs))
    for y in ys:
        cells = []
        for x in xs:
            c = by.get((x, y))
            if c is None:
                cells.append(" " * 10)
            else:
                b = "".join("W" if k < 4 else "E" for k in c["banks"])[:4]
                cells.append(f"{c[field]:5.0f}{b:<5s}")
        print(f"y{y:<4d} " + " ".join(cells))
    col = defaultdict(list)
    for c in cores:
        col[c["px"]].append(c[field])
    print("max   " + " ".join(f"{max(col[x]):5.0f}     " for x in xs))
    print("med   " + " ".join(f"{statistics.median(col[x]):5.0f}     " for x in xs))
