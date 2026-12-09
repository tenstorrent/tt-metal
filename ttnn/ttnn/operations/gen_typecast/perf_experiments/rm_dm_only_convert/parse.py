# usage: parse.py ORDER CSV [LAUNCHES] -> per item: median DEVICE KERNEL DURATION of launches 2..L, per-RISC medians.
# ORDER lines: "REF <case>" (one reference op launch) or "<case> <variant>" (L launches).
import csv, statistics, sys

order = [l.split() for l in open(sys.argv[1]) if l.strip()]
L = int(sys.argv[3]) if len(sys.argv) > 3 else 12
rows = [
    r
    for r in csv.DictReader(open(sys.argv[2]))
    if "OP TYPE" not in r  # device-only CSV (--no-py-zones): every row is a device program, in launch order
    or (r.get("OP TYPE") == "tt_dnn_device" and ("GenericOp" in r["OP CODE"] or "Typecast" in r["OP CODE"]))
]
need = sum(1 if o[0] == "REF" else L for o in order)
if len(rows) == need - 1 and order[0][0] == "REF":
    order = order[1:]  # the profiler sometimes drops the very first program of a session (the reference launch)
    need -= 1
assert len(rows) == need, (len(rows), need)
K = "DEVICE KERNEL DURATION [ns]"
i = 0
for o in order:
    if o[0] == "REF":
        i += 1
        continue
    case, var = o
    g = rows[i + 1 : i + L]
    i += L
    med = statistics.median(float(r[K]) for r in g)

    def risc(n):
        v = [
            float(r[f"DEVICE {n} KERNEL DURATION [ns]"])
            for r in g
            if r.get(f"DEVICE {n} KERNEL DURATION [ns]") not in (None, "", "-")
        ]
        return int(statistics.median(v)) if v else "-"

    print(
        f"{case:<8} {var:<16} {med:>9.0f}  cores={g[0].get('CORE COUNT')}  B={risc('BRISC')} N={risc('NCRISC')} T0={risc('TRISC0')} T1={risc('TRISC1')} T2={risc('TRISC2')}"
    )
