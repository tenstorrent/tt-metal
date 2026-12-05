"""Median DEVICE KERNEL DURATION [ns] of the bench's launches 2..N from one ops_perf_results csv.
usage: python3 bench_median.py <ops_perf_results.csv> [N=12] [first|last]
The bench's op is the most frequent OP CODE of the csv. 'first' (default) takes its first N rows
(the bench launches; with BENCH_HOST=1 the host-timing calls follow them), 'last' its last N rows.
Launch 1 is dropped. No row at all: the side launched no device program (stock on c1 and c4)."""
import collections, csv, statistics, sys

rows = [r for r in csv.DictReader(open(sys.argv[1])) if (r.get("DEVICE KERNEL DURATION [ns]") or "").strip()]
rows.sort(key=lambda r: int(r["GLOBAL CALL COUNT"]))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
mode = sys.argv[3] if len(sys.argv) > 3 else "first"
if not rows:
    print("BENCH_MEDIAN op=None launches=0 (no device program in this report: device time 0)")
    sys.exit(0)
op = collections.Counter(r.get("OP CODE", "") for r in rows).most_common(1)[0][0]
mine = [r for r in rows if r.get("OP CODE", "") == op]
sel = mine[:n] if mode == "first" else mine[-n:]
ns = [float(r["DEVICE KERNEL DURATION [ns]"]) for r in sel]
print(
    f"BENCH_MEDIAN op={op} rows_of_op={len(mine)} launches={len(ns)} mode={mode} "
    f"median_2_to_{n}={statistics.median(ns[1:]):.0f} ns first={ns[0]:.0f} min={min(ns[1:]):.0f} max={max(ns[1:]):.0f}"
)
