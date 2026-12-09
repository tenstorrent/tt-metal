# Host-only: median DEVICE KERNEL DURATION per consecutive block of N op rows of a Tracy ops CSV.
#   python ab_rows.py <csv> <N> [label ...]
import csv
import statistics
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
n = int(sys.argv[2])
labels = sys.argv[3:]
vals = [
    (r.get("OP CODE", "?"), float(r["DEVICE KERNEL DURATION [ns]"]))
    for r in rows
    if r.get("DEVICE KERNEL DURATION [ns]")
]
for i in range(0, len(vals), n):
    block = vals[i : i + n]
    label = labels[i // n] if i // n < len(labels) else str(i // n)
    print(f"{label:40s} {block[0][0]:28s} median {statistics.median(v for _, v in block):8.0f}  n={len(block)}")
