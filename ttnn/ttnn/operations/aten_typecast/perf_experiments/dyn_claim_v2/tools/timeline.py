"""timeline.py <tag> [cell_filter] : per-launch zone timeline of a test_dcv2_perf run (latency_chain/tools/timeline.py
adapted). Reads results/perf_<tag>.json (launch order) and results/profiler_chip<CHIP>/.logs/profile_log_device.csv
(the device log of the most recent run only). Per launch: each zone's START / END relative to that core's earliest
kernel start, p50 over cores (ns); end_p50 / end_max = core's last kernel end; dur = first start -> last end."""
import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

res = Path(__file__).resolve().parent.parent / "results"
tag = sys.argv[1]
filt = sys.argv[2] if len(sys.argv) > 2 else ""
rows = json.loads((res / f"perf_{tag}.json").read_text())["rows"]
dev = res / f"profiler_chip{os.environ.get('CHIP', '7')}" / ".logs" / "profile_log_device.csv"
with open(dev) as f:
    freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rd = csv.reader(f)
    next(rd)
    ev = defaultdict(list)
    order = []
    for r in rd:
        op = r[7].strip()
        if op not in ev:
            order.append(op)
        ev[op].append(((r[1].strip(), r[2].strip()), r[3].strip(), r[10].strip(), r[11].strip(), int(r[5])))
assert len(order) == len(rows), f"{len(order)} launches in the log vs {len(rows)} rows"
COLS = [
    ("rd_iss_e", "NCRISC:reader_issue:E"),
    ("rd_drn_e", "NCRISC:reader_drain:E"),
    ("u_init_e", "TRISC_0:compute_init:E"),
    ("u_wait_e", "TRISC_0:compute_wait_first:E"),
    ("u_conv_e", "TRISC_0:compute_convert:E"),
    ("p_conv_e", "TRISC_2:compute_convert:E"),
    ("w_wait_e", "BRISC:writer_wait_first:E"),
    ("w_strm_e", "BRISC:writer_stream:E"),
    ("w_bar_e", "BRISC:writer_barrier:E"),
]


def analyse(op):
    per_core = defaultdict(dict)
    for core, risc, name, typ, t in ev[op]:
        key = f"{risc}:{name}:{'S' if typ == 'ZONE_START' else 'E'}"
        d = per_core[core]
        if typ == "ZONE_START":
            d.setdefault(key, t)
        else:
            d[key] = t
    t0, tend = {}, {}
    for core, d in per_core.items():
        t0[core] = min(t for k, t in d.items() if k.endswith("-KERNEL:S"))
        tend[core] = max(t for k, t in d.items() if k.endswith("-KERNEL:E"))
    g0 = min(t0.values())
    out = {"dur": (max(tend.values()) - g0) / freq * 1000}
    for col, key in COLS:
        v = [(d[key] - t0[c]) / freq * 1000 for c, d in per_core.items() if key in d]
        out[col] = statistics.median(v) if v else float("nan")
    ends = [(tend[c] - g0) / freq * 1000 for c in per_core]
    out["end_p50"] = statistics.median(ends)
    out["end_max"] = max(ends)
    out["skew50"] = statistics.median([(t0[c] - g0) / freq * 1000 for c in per_core])
    out["skewmax"] = max((t0[c] - g0) / freq * 1000 for c in per_core)
    return out


hdr = ["dev_ns", "dur"] + [c for c, _ in COLS] + ["end_p50", "end_max", "skew50", "skewmax"]
cur = None
for row, op in zip(rows, order):
    if filt and filt not in row["cell"]:
        continue
    if row["cell"] != cur:
        cur = row["cell"]
        print(f"\n{cur}\n  {'variant':10s} r " + " ".join(f"{h:>8s}" for h in hdr))
    a = analyse(op)
    vals = [row["ns"], a["dur"]] + [a[c] for c, _ in COLS] + [a["end_p50"], a["end_max"], a["skew50"], a["skewmax"]]
    print(f"  {row['variant']:10s} {row['round']} " + " ".join(f"{v:8.0f}" for v in vals))
