"""Per-launch zone summary of a test_nl_perf run's device log (results/prof_<tag>/.logs/profile_log_device.csv).

usage: python tools/zones.py <tag>
Launches are labelled from results/perf_<tag>.json (rows are in launch order). Per launch: the span (first kernel start
to last kernel end over all cores / RISCs), and per (RISC, zone) the median / max over cores of the zone duration (ns).
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent.parent
tag = sys.argv[1]
rows = json.load(open(here / "results" / f"perf_{tag}.json"))["rows"]
log = here / "results" / f"prof_{tag}" / ".logs" / "profile_log_device.csv"
with open(log) as f:
    freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rd = csv.reader(f)
    next(rd)
    zones = defaultdict(lambda: defaultdict(dict))
    span = defaultdict(lambda: [None, None])
    starts = {}
    for r in rd:
        op, core, risc, name, typ, t = (
            r[7].strip(),
            (r[1].strip(), r[2].strip()),
            r[3].strip(),
            r[10].strip(),
            r[11].strip(),
            int(r[5]),
        )
        key = (op, core, risc, name)
        if typ == "ZONE_START":
            starts[key] = t
            if name.endswith("-KERNEL"):
                s = span[op]
                s[0] = t if s[0] is None else min(s[0], t)
        elif typ == "ZONE_END" and key in starts:
            zones[op][(risc, name)][core] = t - starts.pop(key)
            if name.endswith("-KERNEL"):
                s = span[op]
                s[1] = t if s[1] is None else max(s[1], t)
ops = sorted(zones, key=int)
assert len(ops) == len(rows), (len(ops), len(rows))
show = [
    ("TRISC_1", "compute_convert"),
    ("TRISC_2", "compute_convert"),
    ("TRISC_0", "compute_convert"),
    ("BRISC", "writer_total"),
]
for op, row in zip(ops, rows):
    s = span[op]
    line = f"{row['cell']:24s} {row['variant']:8s} kernel={row['ns']:7.0f} span={(s[1] - s[0]) / freq * 1000:7.0f}"
    for risc, name in show:
        v = sorted(c / freq * 1000 for c in zones[op].get((risc, name), {}).values())
        if v:
            line += f" | {risc[-1] if risc.startswith('TRISC') else risc[0]}:{name[:7]} p50={statistics.median(v):5.0f} max={v[-1]:5.0f}"
    line += f" cores={len(zones[op].get(('TRISC_1', 'compute_convert'), {}))}"
    print(line)
