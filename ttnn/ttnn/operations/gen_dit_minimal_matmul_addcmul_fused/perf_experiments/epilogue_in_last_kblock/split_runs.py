"""Host-only: split a profile_log_device.csv into one file per 'run host ID' (one op launch each), in id order.
Usage: split_runs.py <device.csv> <out_prefix>  -> <out_prefix>.<k>.csv (k = 0.. in launch order)"""
import sys

src, pre = sys.argv[1], sys.argv[2]
lines = open(src).read().splitlines()
head, rows = lines[:2], lines[2:]
by = {}
for ln in rows:
    by.setdefault(int(ln.split(",")[7]), []).append(ln)
for k, rid in enumerate(sorted(by)):
    open(f"{pre}.{k}.csv", "w").write("\n".join(head + by[rid]) + "\n")
    print(f"{pre}.{k}.csv run_id={rid} rows={len(by[rid])}")
