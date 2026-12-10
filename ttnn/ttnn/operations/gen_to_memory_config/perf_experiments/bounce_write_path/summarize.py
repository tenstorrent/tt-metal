"""summarize.py LOG CSV TAG VARIANTS: one line per variant (CSV program groups in first-appearance order = variant
run order): median / min / max of DEVICE KERNEL DURATION over launches 2..N, and PASS/FAIL of the bit-exact check."""
import csv
import re
import statistics
import sys
from collections import OrderedDict

log, report, tag, variants = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
text = open(log, errors="replace").read()
failed = set(re.findall(r"^FAILED \S+::test_bounce_write\[(\S+?)\]", text, re.M))
case = (re.findall(r"BENCH_VARIANT case=(\S+)", text) or ["?"])[0]
groups = OrderedDict()
for row in csv.DictReader(open(report)):
    if row.get("OP TYPE") != "tt_dnn_device" or "Generic" not in row["OP CODE"]:
        continue
    groups.setdefault(row.get("PROGRAM HASH") or row["ATTRIBUTES"], []).append(
        float(row["DEVICE KERNEL DURATION [ns]"])
    )
vals = list(groups.values())
for i, v in enumerate(variants):
    d = vals[i] if i < len(vals) else []
    tail = d[1:]
    status = "FAIL" if v in failed else "PASS"
    if tail:
        print(
            f"{tag} {case} {v:24s} {status} n={len(tail)} median={statistics.median(tail):.0f} min={min(tail):.0f} max={max(tail):.0f}"
        )
    else:
        print(f"{tag} {case} {v:24s} {status} n=0")
