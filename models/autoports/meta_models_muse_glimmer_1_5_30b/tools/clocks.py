#!/usr/bin/env python3
"""clocks.py SECONDS: samples AICLK and board power of every chip while something else runs; prints per chip the mean and the
lowest clock and the mean and highest power over the samples above IDLE_W (a busy chip)."""
import glob, sys, time
IDLE_W = 85
dev = sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk")); rd = lambda p: float(open(p).read().split()[0])  # noqa: E731
pw = [sorted(glob.glob(d.replace("tt_aiclk", "device/hwmon/hwmon*/power1_input"))) for d in dev]
S = [[] for _ in dev]; end = time.time() + float(sys.argv[1]); log = len(sys.argv) > 2
while time.time() < end:
    row = [(rd(d), rd(p[0]) / 1e6 if p else 0) for d, p in zip(dev, pw)]
    for s, r in zip(S, row):
        s.append(r)
    if log:
        print(f"{time.time():.2f} " + " ".join(f"{c:.0f}/{w:.0f}W" for c, w in row), flush=True)
    time.sleep(0.1)
for i, s in enumerate(S):
    b = [x for x in s if x[1] > IDLE_W] or [(0, 0)]
    print(f"CLOCK chip {i}: busy samples {len(b)}, AICLK mean {sum(x[0] for x in b)/len(b):.0f} min {min(x[0] for x in b):.0f}, power mean {sum(x[1] for x in b)/len(b):.0f} max {max(x[1] for x in b):.0f} W")
