"""report.py <csv> <cases,comma> <variants,comma> [launches]: the --no-py-zones ops CSV has no signposts; rows are in
dispatch order = cases x variants x launches (1 program per call). Median over launches 2..N."""
import csv, statistics, sys

rows = list(csv.DictReader(open(sys.argv[1])))
cases = sys.argv[2].split(",")
vs = sys.argv[3].split(",")
L = int(sys.argv[4]) if len(sys.argv) > 4 else 12
if "OP CODE" in rows[0]:  # signposts present: keep only rows inside B<case>_<v> .. E<case>_<v>
    keep, inside = [], False
    for r in rows:
        if r.get("OP TYPE") == "signpost":
            inside = r["OP CODE"].startswith("B")
            continue
        if inside and r["DEVICE KERNEL DURATION [ns]"].strip():
            keep.append(r)
    rows = keep
assert len(rows) == len(cases) * len(vs) * L, (len(rows), len(cases), len(vs), L)
K = [
    "DEVICE KERNEL DURATION [ns]",
    "DEVICE BRISC KERNEL DURATION [ns]",
    "DEVICE NCRISC KERNEL DURATION [ns]",
    "DEVICE KERNEL FIRST TO LAST START [ns]",
]
print(
    f"{'case':7s} {'variant':8s} {'kernel_ns':>9s} {'min':>6s} {'max':>6s} {'brisc':>6s} {'ncrisc':>6s} {'skew':>5s} {'vs_first':>8s}"
)
i = 0
for c in cases:
    first = None
    for v in vs:
        g = rows[i : i + L][1:]
        i += L
        m = [statistics.median(float(r[k]) for r in g) for k in K]
        ks = [float(r[K[0]]) for r in g]
        first = first or m[0]
        print(
            f"{c:7s} {v:8s} {m[0]:9.0f} {min(ks):6.0f} {max(ks):6.0f} {m[1]:6.0f} {m[2]:6.0f} {m[3]:5.0f} {m[0]/first:8.3f}"
        )
