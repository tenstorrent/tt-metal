"""Median DEVICE KERNEL DURATION [ns] of the bench's launches 2..N from one ops_perf_results csv.
usage: python3 bench_median.py <ops_perf_results.csv> [N=12]
The bench's op is the most frequent OP CODE of the csv other than softmax (BENCH_AB=1 markers);
its last N rows are the launches, launch 1 is dropped."""
import collections, csv, statistics, sys

rows = [
    r
    for r in csv.DictReader(open(sys.argv[1]))
    if (r.get("DEVICE KERNEL DURATION [ns]") or "").strip() and "softmax" not in r.get("OP CODE", "").lower()
]
rows.sort(key=lambda r: int(r["GLOBAL CALL COUNT"]))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
op = collections.Counter(r.get("OP CODE", "") for r in rows).most_common(1)[0][0]
last = [r for r in rows if r.get("OP CODE", "") == op][-n:]
ns = [float(r["DEVICE KERNEL DURATION [ns]"]) for r in last]
print(
    f"BENCH_MEDIAN op={op} launches={len(ns)} "
    f"median_2_to_{n}={statistics.median(ns[1:]):.0f} ns first={ns[0]:.0f} min={min(ns[1:]):.0f} max={max(ns[1:]):.0f}"
)
