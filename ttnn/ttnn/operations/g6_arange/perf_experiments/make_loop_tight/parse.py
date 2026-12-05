"""python3 parse.py <ops_csv> <case,..> <variant,..>  -> DEVICE KERNEL DURATION [ns] of the 2nd (warm) launch
of each test, in pytest order (case-major, variant-minor)."""
import csv
import sys

rows = [r for r in csv.DictReader(open(sys.argv[1])) if "generic" in r.get("OP CODE", "").lower()]
cases, variants = sys.argv[2].split(","), sys.argv[3].split(",")
order = [(c, v) for c in cases for v in variants]
print(len(rows), "generic rows,", 2 * len(order), "expected")
for i, (c, v) in enumerate(order):
    r = rows[2 * i + 1]
    print(f"{c:16s} v{v:4s} {int(r['DEVICE KERNEL DURATION [ns]']):>10d}")
