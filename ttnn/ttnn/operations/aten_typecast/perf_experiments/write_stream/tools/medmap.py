"""medmap.py tag case variant [field=brisc]: per-core map of the median (over rounds) offset-corrected end, with banks."""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

res = Path(__file__).resolve().parent.parent / "results"
d = json.loads((res / f"perf_{sys.argv[1]}.json").read_text())
case, var = sys.argv[2], sys.argv[3]
field = sys.argv[4] if len(sys.argv) > 4 else "brisc"
rs = [r for r in d["rows"] if r["case"] == case and r["variant"] == var]
acc, banks = defaultdict(list), {}
for r in rs:
    for c in r["cores"]:
        acc[(c["px"], c["py"])].append(c[field])
        banks[(c["px"], c["py"])] = c["banks"]
xs = sorted({k[0] for k in acc})
ys = sorted({k[1] for k in acc})
print(
    f"{case} {var} [{field}] median of {len(rs)}; dkd {[int(r['ns']) for r in rs]} go {[int(r['real_go']) for r in rs]}"
)
print("      " + " ".join(f"x{x:<9d}" for x in xs))
for y in ys:
    row = []
    for x in xs:
        if (x, y) in acc:
            b = "".join("W" if k < 4 else "E" for k in banks[(x, y)])[:4]
            row.append(f"{statistics.median(acc[(x, y)]):5.0f}{b:<5s}")
        else:
            row.append(" " * 10)
    print(f"y{y:<4d} " + " ".join(row))
col = defaultdict(list)
for k, v in acc.items():
    col[k[0]].append(statistics.median(v))
print("max   " + " ".join(f"{max(col[x]):5.0f}     " for x in xs))
print("med   " + " ".join(f"{statistics.median(col[x]):5.0f}     " for x in xs))
