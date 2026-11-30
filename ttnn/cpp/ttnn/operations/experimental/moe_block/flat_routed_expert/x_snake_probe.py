"""Reads generated/profiler/.logs/profile_log_device.csv (run with TT_METAL_DEVICE_PROFILER=1, MOE_PERF_RUNS=1, the
x_snake_probe.patch applied) and prints the x snake's per-core first / last arrival and per-hop rates.
usage: python3 -I x_snake_probe.py [piece_bytes=8704] > summary"""
import csv, collections, statistics, sys

PIECE = float(sys.argv[1]) if len(sys.argv) > 1 else 8704.0
F = 1350.0
rows = [
    r for r in csv.reader(open("generated/profiler/.logs/profile_log_device.csv")) if len(r) > 12 and r[0].isdigit()
]
z = [r for r in rows if r[10].startswith("XF-") and r[11] == "ZONE_START"]
run = sorted({r[7] for r in z}, key=int)[-1]
cores = collections.defaultdict(lambda: collections.defaultdict(list))
for r in z:
    if r[7] == run:
        cores[(int(r[1]), int(r[2]))][r[10]].append(int(r[5]))
t0 = min(v["XF-ALL"][0] for v in cores.values())
us = lambda t: (t - t0) / F
first = {c: us(v["XF-RECV-FIRST"][0]) for c, v in cores.items() if v["XF-RECV-FIRST"]}
last = {c: us(v["XF-RECV-LAST"][0]) for c, v in cores.items() if v["XF-RECV-LAST"]}
rates = []
for v in cores.values():
    p = sorted(v["XF-P"])
    rates += [128 * PIECE / ((p[i] - p[i - 1]) / F) / 1e3 for i in range(1, len(p))]
print("cores", len(cores))
print(
    "first piece: earliest %.1f us, latest %.1f us (spread %.1f)"
    % (min(first.values()), max(first.values()), max(first.values()) - min(first.values()))
)
print(
    "last piece : earliest %.1f us, latest %.1f us (skew %.1f)"
    % (min(last.values()), max(last.values()), max(last.values()) - min(last.values()))
)
print(
    "128-piece window rate GB/s: median %.1f  p90 %.1f  max %.1f  min %.1f"
    % (statistics.median(rates), sorted(rates)[int(0.9 * len(rates))], max(rates), min(rates))
)
