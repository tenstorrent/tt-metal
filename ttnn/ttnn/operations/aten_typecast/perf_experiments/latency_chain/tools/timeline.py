"""timeline.py <tag> : per-core event timeline of every launch of a test_lc_perf run (needs the run's raw profiler log;
the kept runs' output is saved as results/timeline_<tag>.txt).

Reads results/perf_<tag>.json (launch order -> (case, variant)) and results/prof_<tag>/.logs/profile_log_device.csv.
For each launch: each zone's START / END relative to that core's earliest kernel start, p50 over cores (ns); `end` is
the core's last kernel end (p50 / max), `dur` the launch's global span (first kernel start -> last kernel end).
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

res = Path(__file__).resolve().parent.parent / "results"
tag = sys.argv[1]
rows = json.loads((res / f"perf_{tag}.json").read_text())["rows"]
dev = res / f"prof_{tag}" / ".logs" / "profile_log_device.csv"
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
    ("nc_k_s", "NCRISC:NCRISC-KERNEL:S"),
    ("rd_iss_s", "NCRISC:reader_issue:S"),
    ("rd_iss_e", "NCRISC:reader_issue:E"),
    ("rd_drn_e", "NCRISC:reader_drain:E"),
    ("u_init_e", "TRISC_0:compute_init:E"),
    ("u_wait_e", "TRISC_0:compute_wait_first:E"),
    ("u_conv_s", "TRISC_0:compute_convert:S"),
    ("u_conv_e", "TRISC_0:compute_convert:E"),
    ("m_conv_e", "TRISC_1:compute_convert:E"),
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
        ks = [t for k, t in d.items() if k.endswith("-KERNEL:S")]
        ke = [t for k, t in d.items() if k.endswith("-KERNEL:E")]
        t0[core] = min(ks)
        tend[core] = max(ke)
    g0 = min(t0.values())
    out = {"cores": len(per_core), "dur": (max(tend.values()) - g0) / freq * 1000}
    for col, key in COLS:
        v = [(d[key] - t0[c]) / freq * 1000 for c, d in per_core.items() if key in d]
        out[col] = statistics.median(v) if v else float("nan")
    ends = [(tend[c] - t0[c]) / freq * 1000 for c in per_core]
    out["end_p50"] = statistics.median(ends)
    out["end_max"] = max(ends)
    out["start_skew"] = statistics.median([(t0[c] - g0) / freq * 1000 for c in per_core])
    return out


hdr = ["dev_ns", "dur"] + [c for c, _ in COLS] + ["end_p50", "end_max", "skew50"]
cur = None
for row, op in zip(rows, order):
    if row["case"] != cur:
        cur = row["case"]
        print(f"\n{cur}\n  {'variant':12s} " + " ".join(f"{h:>8s}" for h in hdr))
    a = analyse(op)
    vals = [row["ns"], a["dur"]] + [a[c] for c, _ in COLS] + [a["end_p50"], a["end_max"], a["start_skew"]]
    print(f"  {row['variant']:12s} " + " ".join(f"{v:8.0f}" for v in vals))
