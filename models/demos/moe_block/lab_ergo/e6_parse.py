"""Per-op device time of the block from a tracy ops CSV: python3 e6_parse.py <csv> [skip_first_n_per_op].
Each op's k-th occurrence on each device are one call: its time = the slowest chip's DEVICE KERNEL DURATION; prints the
median over calls (after skipping the first n), min, max, and the largest FIRST TO LAST START."""
import csv
import statistics as st
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 1
dur = [k for k in rows[0] if k.startswith("DEVICE KERNEL DURATION")][0]
f2l = ([k for k in rows[0] if "FIRST TO LAST" in k] or [None])[0]
per = defaultdict(lambda: defaultdict(list))  # op -> device -> [(dur, f2l)]
for r in rows:
    if not r.get(dur) or r[dur] in ("", "-"):
        continue
    f = float(r[f2l]) / 1e3 if f2l and r[f2l] not in ("", "-") else 0.0
    per[r["OP CODE"]][r["DEVICE ID"]].append((float(r[dur]) / 1e3, f))
for op, devs in per.items():
    n = min(len(v) for v in devs.values())
    calls = [max(devs[d][i][0] for d in devs) for i in range(n)]
    f2 = max(devs[d][i][1] for d in devs for i in range(n))
    vals = calls[skip:] or calls
    print(f"{op:40} calls {n:3} chips {len(devs)}  median {st.median(vals):9.1f} us  min {min(vals):9.1f}  "
          f"max {max(vals):9.1f}  first-to-last {f2:5.1f} us")
