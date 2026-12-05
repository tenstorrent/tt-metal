"""python3 parse.py <ops_csv> <case,..> <variant,...>  -> device kernel ns per (case,variant) in test order."""
import csv, sys

rows = [r for r in csv.DictReader(open(sys.argv[1])) if "generic" in r.get("OP CODE", "").lower()]
cases = sys.argv[2].split(",")
variants = sys.argv[3].split(",")
order = [(c, v) for c in cases for v in variants]
print(len(rows), "generic rows,", len(order), "expected")
for (c, v), r in zip(order, rows):
    print(f"{c:14s} {v:22s} {int(r['DEVICE KERNEL DURATION [ns]']):>10d}")
