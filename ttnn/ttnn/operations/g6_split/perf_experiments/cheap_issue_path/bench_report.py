"""bench_report.py - device kernel time per call from a profiled bench_cases.py run (g6_split, r01).

usage: python3 generated/meta/g6_split/bench/bench_report.py <ops_perf_results*.csv>
       (the path printed as "SAFE_PYTEST: PROFILER CSV: <path>" by scripts/run_safe_pytest.sh --profile)

For every block BENCH_B_<impl> .. BENCH_E_<impl> (launch 1 of the block lies before its start
signpost): the device programs inside the block are split into calls of equal program count
(programs per call = programs / calls, calls = BENCH_LAUNCHES - 1, default 11), each call is the
SUM of the DEVICE KERNEL DURATION [ns] of its programs (the lead's metric of record), and the line
gives the median, min and max over the calls. Prints one BENCH_RESULT line per block and a ratio
line g6/stock when both blocks are present. Standard library only.
"""

import csv
import os
import statistics
import sys

DUR = "DEVICE KERNEL DURATION [ns]"
EXTRA = {
    "skew": "DEVICE KERNEL FIRST TO LAST START [ns]",
    "brisc": "DEVICE BRISC KERNEL DURATION [ns]",
    "ncrisc": "DEVICE NCRISC KERNEL DURATION [ns]",
    "core_max": "DEVICE KERNEL DURATION PER CORE MAX [ns]",
    "dm0B": "TENSIX DM 0 MAX KERNEL SIZE [B]",
    "dm1B": "TENSIX DM 1 MAX KERNEL SIZE [B]",
    "cores": "CORE COUNT",
}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def main(path):
    calls = int(os.environ.get("BENCH_LAUNCHES", "12")) - 1
    rows = list(csv.DictReader(open(path)))
    blocks, current, medians = [], None, {}
    for row in rows:
        code = row.get("OP CODE", "") or row.get("OP NAME", "")
        kind = row.get("OP TYPE", "")
        if kind == "signpost" or code.startswith("BENCH_"):
            if code.startswith("BENCH_B_"):
                current = (code[len("BENCH_B_") :], [])
            elif code.startswith("BENCH_E_") and current is not None:
                blocks.append(current)
                current = None
            continue
        if current is not None and row.get(DUR) not in (None, ""):
            current[1].append((code, float(row[DUR]), {k: _f(row.get(c)) for k, c in EXTRA.items()}))
    if not blocks:
        print("BENCH_RESULT none: no BENCH_B_/BENCH_E_ signposts in this report (run with --profile)")
        return 1
    for impl, progs in blocks:
        if not progs:
            print(f"BENCH_RESULT impl={impl} calls={calls} programs_per_call=0 median_ns=0 (no device program)")
            medians[impl] = 0.0
            continue
        if len(progs) % calls:
            print(f"BENCH_RESULT impl={impl} WARNING {len(progs)} programs do not divide into {calls} calls")
        per = max(1, len(progs) // calls)
        sums = [sum(d for _, d, _ in progs[i * per : (i + 1) * per]) for i in range(len(progs) // per)]
        extra = " ".join(f"{k}={statistics.median([e[k] for _, _, e in progs]):.0f}" for k in EXTRA)
        med = statistics.median(sums)
        medians[impl] = med
        ops = ",".join(sorted({c for c, _, _ in progs}))
        print(
            f"BENCH_RESULT impl={impl} calls={len(sums)} programs_per_call={per} median_ns={med:.0f} "
            f"min_ns={min(sums):.0f} max_ns={max(sums):.0f} ops={ops} | per-program medians: {extra}"
        )
    for impl, med in medians.items():
        if impl != "stock" and medians.get("stock"):
            print(
                f"BENCH_RATIO {impl}/stock={med / medians['stock']:.3f}"
                + (f" {impl}/g6={med / medians['g6']:.3f}" if medians.get("g6") else "")
            )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
