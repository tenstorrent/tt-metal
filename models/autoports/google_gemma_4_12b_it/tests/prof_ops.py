"""Per-op-code totals from a tracy ops_perf_results CSV (one device): count, summed device kernel duration, summed
op-to-op latency, per op code; plus the totals. Eager runs carry op names; use prof_timeline.py for traced spans.

Usage: python tests/prof_ops.py <ops_perf_results.csv> [device id (default: first)] [min global call count]
"""
import collections
import csv
import sys


def main():
    path = sys.argv[1]
    want = sys.argv[2] if len(sys.argv) > 2 else None
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    tot = collections.defaultdict(lambda: [0, 0.0, 0.0])
    with open(path) as f:
        for r in csv.DictReader(f):
            if want is None:
                want = r["DEVICE ID"]
            if r["DEVICE ID"] != want or not r["DEVICE KERNEL DURATION [ns]"]:
                continue
            if int(r["GLOBAL CALL COUNT"] or 0) < first:
                continue
            key = r["OP CODE"]
            t = tot[key]
            t[0] += 1
            t[1] += float(r["DEVICE KERNEL DURATION [ns]"]) / 1e3
            t[2] += float(r["OP TO OP LATENCY [ns]"] or 0) / 1e3
    n = sum(v[0] for v in tot.values())
    k = sum(v[1] for v in tot.values())
    g = sum(v[2] for v in tot.values())
    print(f"device {want}: {n} ops, kernel {k/1e3:.2f} ms, op-to-op {g/1e3:.2f} ms")
    print(f"{'op':48s} {'n':>5s} {'kernel ms':>10s} {'%':>6s} {'us/op':>8s} {'gap ms':>8s}")
    for key, (c, d, l) in sorted(tot.items(), key=lambda kv: -kv[1][1]):
        print(f"{key[:48]:48s} {c:5d} {d/1e3:10.2f} {100*d/k:6.1f} {d/c:8.1f} {l/1e3:8.2f}")


if __name__ == "__main__":
    main()
