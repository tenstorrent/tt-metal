#!/usr/bin/env python3
"""b54_kparse.py <cpp_device_perf_report.csv> [dev] : per-program kernel durations (us) on a device in call order + per-RISC durations (BR NC T0 T1 T2)."""
import csv
import sys

dev = sys.argv[2] if len(sys.argv) > 2 else "0"
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["DEVICE ID"] == dev]
rows.sort(key=lambda r: int(r["GLOBAL CALL COUNT"]))
f = lambda r, k: round(float(r[k] or 0) / 1e3, 1)
print("ops", len(rows))
for i, r in enumerate(rows):
    print(
        i,
        "cores",
        r["CORE COUNT"],
        "kernel",
        f(r, "DEVICE KERNEL DURATION [ns]"),
        "| BR",
        f(r, "DEVICE BRISC KERNEL DURATION [ns]"),
        "NC",
        f(r, "DEVICE NCRISC KERNEL DURATION [ns]"),
        "T0",
        f(r, "DEVICE TRISC0 KERNEL DURATION [ns]"),
        "T1",
        f(r, "DEVICE TRISC1 KERNEL DURATION [ns]"),
        "T2",
        f(r, "DEVICE TRISC2 KERNEL DURATION [ns]"),
    )
