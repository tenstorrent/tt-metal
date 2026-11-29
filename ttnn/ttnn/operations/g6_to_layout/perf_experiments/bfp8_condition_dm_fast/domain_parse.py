# Pairs the GenericOp / stock rows of an ops CSV (launch order) with the DOMAIN_SEQ lines of a test_domain log.
import csv
import re
import statistics
import sys

log, ops_csv = sys.argv[1], sys.argv[2]
seq = [l.split()[1:3] for l in open(log, errors="ignore") if l.startswith("DOMAIN_SEQ")]
rows = list(csv.DictReader(open(ops_csv)))
dev = [r for r in rows if r.get("DEVICE KERNEL DURATION [ns]", "").strip()]
if len(dev) != len(seq):
    print(f"row count {len(dev)} != launches {len(seq)}; op codes: {sorted(set(r['OP CODE'] for r in dev))}")
res = {}
for (name, impl), r in zip(seq, dev):
    res.setdefault((name, impl), []).append(float(r["DEVICE KERNEL DURATION [ns]"]))
names = list(dict.fromkeys(n for n, _ in seq))
for n in names:
    med = {i: statistics.median(res[(n, i)][1:]) for i in ("orig", "new", "stock") if (n, i) in res}
    print(
        f"{n:16s} orig={med['orig']:9.0f} new={med['new']:9.0f} stock={med['stock']:9.0f} "
        f"new/orig={med['new'] / med['orig']:.3f} new/stock={med['new'] / med['stock']:.3f}"
    )
