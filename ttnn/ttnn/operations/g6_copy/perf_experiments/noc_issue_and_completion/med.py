# median DEVICE KERNEL DURATION [ns] of launches 2..N in each bench log (tolerates a CSV without OP CODE)
import csv, re, statistics, sys

for log in sys.argv[1:]:
    txt = open(log, errors="replace").read()
    m = re.search(r"PROFILER CSV: (\S+)", txt)
    if not m:
        print(log, "NO_CSV")
        continue
    v = [
        float(r["DEVICE KERNEL DURATION [ns]"])
        for r in csv.DictReader(open(m.group(1)))
        if r.get("DEVICE KERNEL DURATION [ns]")
    ]
    print(
        f"{log.split('/')[-2]:14s} {log.split('/')[-1][:-4]:10s} n={len(v)} median2..={statistics.median(v[1:]):.0f} ok={'BENCH_OK' in txt}"
    )
