"""Print the device kernel duration of every generic-op row in an ops_perf_results CSV (call order)."""
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    code = r.get("OP CODE", "")
    d = r.get("DEVICE KERNEL DURATION [ns]", "")
    if d and ("Generic" in code or "generic" in code.lower()):
        print(f"OP {code} {float(d) / 1000:.1f} us")
