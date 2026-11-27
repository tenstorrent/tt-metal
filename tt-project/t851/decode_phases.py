#!/usr/bin/env python3
"""t851: per-decode phase table from `VAE decode profile` blocks in job logs.

Usage: decode_phases.py <label>=<log> [<label>=<log> ...] > table-decode.md
Times in the logs are UTC; the table shows PST (UTC-8).
"""
import re
import sys
from datetime import datetime, timedelta

HEAD = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\.\d+ .*_report_profile:\d+ - VAE decode profile: ([\d.]+) s over (\d+) waves / (\d+) units")
PHASE = re.compile(r"_report_profile:\d+ -\s+(device \(dispatch\)|readback_join|readback|host_prep|blend|upload)\s+([\d.]+) s")

print("| job | # in log | PST | units | decode s | device s | readback s | readback_join s | host_prep s | upload s | blend s | rest s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    block, n = None, 0

    def flush():
        if block is None:
            return
        when, total, units, phases = block
        keys = ["device (dispatch)", "readback", "readback_join", "host_prep", "upload", "blend"]
        rest = total - sum(phases.get(k, 0.0) for k in keys)
        cells = " | ".join(f"{phases.get(k, 0.0):.2f}" for k in keys)
        print(f"| {label} | {n} | {when:%H:%M:%S} | {units} | {total:.2f} | {cells} | {rest:.2f} |")

    for line in open(path, errors="replace"):
        m = HEAD.search(line)
        if m:
            flush()
            n += 1
            when = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") - timedelta(hours=8)
            block = (when, float(m.group(2)), m.group(4), {})
            continue
        m = PHASE.search(line)
        if m and block is not None:
            block[3].setdefault(m.group(1), float(m.group(2)))
    flush()
