"""Summarize an ops_perf_results CSV of test_dtype_pairs_grid_perf.py: per case median stock vs ours (REPS each)."""

import statistics
import sys

import pandas as pd

reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
labels = sys.argv[3].split(",") if len(sys.argv) > 3 else None
df = pd.read_csv(sys.argv[1])
df = df[df["DEVICE KERNEL DURATION [ns]"].notna()]
d = df["DEVICE KERNEL DURATION [ns]"].tolist()
ops = df["OP CODE"].tolist()
n = len(d) // (2 * reps)
for i in range(n):
    s = d[i * 2 * reps : i * 2 * reps + reps]
    o = d[i * 2 * reps + reps : (i + 1) * 2 * reps]
    label = labels[i] if labels and i < len(labels) else str(i)
    ratio = statistics.median(o) / statistics.median(s)
    flag = "  SLOWER" if ratio > 1.0 else ""
    print(f"{label:28s} stock {statistics.median(s):8.0f} ours {statistics.median(o):8.0f} ratio {ratio:.3f}{flag}")
