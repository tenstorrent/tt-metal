"""Median DEVICE KERNEL DURATION [ns] per impl block (BENCH_B_/BENCH_E_ signposts). Stdlib only."""
import csv
import os
import statistics
import sys

DUR = "DEVICE KERNEL DURATION [ns]"


def main(path):
    calls = int(os.environ.get("BENCH_LAUNCHES", "12")) - 1
    blocks, cur = [], None
    for row in csv.DictReader(open(path)):
        code = row.get("OP CODE", "") or row.get("OP NAME", "")
        if row.get("OP TYPE", "") == "signpost" or code.startswith("BENCH_"):
            if code.startswith("BENCH_B_"):
                cur = (code[8:], [])
            elif code.startswith("BENCH_E_") and cur is not None:
                blocks.append(cur)
                cur = None
            continue
        if cur is not None and row.get(DUR) not in (None, ""):
            cur[1].append(float(row[DUR]))
    med = {}
    for impl, d in blocks:
        per = max(1, len(d) // calls)
        sums = [sum(d[i * per : (i + 1) * per]) for i in range(len(d) // per)]
        med[impl] = statistics.median(sums)
        print(
            f"RESULT {impl:28s} median_ns={med[impl]:9.0f} min={min(sums):9.0f} max={max(sums):9.0f} progs/call={per}"
        )
    for impl, m in med.items():
        r = [f"vs_{b}={m / med[b]:.3f}" for b in ("g6", "stock") if b in med and b != impl]
        print(f"RATIO {impl:28s} {' '.join(r)}")


if __name__ == "__main__":
    main(sys.argv[1])
