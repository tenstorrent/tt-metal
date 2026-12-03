import csv, re, statistics, sys

# median DEVICE KERNEL DURATION [ns] of launches 2..N + per-RISC medians + kernel sources (proof of variant)
for log in sys.argv[1:]:
    txt = open(log, errors="replace").read()
    m = re.search(r"PROFILER CSV: (\S+)", txt)
    if not m:
        print(log, "NO_CSV")
        continue
    rows = [r for r in csv.DictReader(open(m.group(1))) if r.get("DEVICE KERNEL DURATION [ns]")]
    med = (
        lambda k: statistics.median(float(r[k]) for r in rows[1:] if r.get(k))
        if any(r.get(k) for r in rows[1:])
        else -1
    )
    srcs = sorted({s.strip(" '[]").split("/")[-1] for s in rows[-1].get("DATA MOVEMENT KERNEL SOURCE", "?").split(";")})
    print(
        f"{log.split('/')[-1][:-4]:22s} n={len(rows)} med={med('DEVICE KERNEL DURATION [ns]'):.0f} "
        f"brisc={med('DEVICE BRISC KERNEL DURATION [ns]'):.0f} ncrisc={med('DEVICE NCRISC KERNEL DURATION [ns]'):.0f} "
        f"cores={rows[-1].get('CORE COUNT', '?')} ok={'BENCH_OK' in txt} k={srcs}"
    )
