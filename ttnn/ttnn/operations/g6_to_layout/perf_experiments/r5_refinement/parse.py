# parse.py <csv> <launches> <nblocks>: median device kernel ns per block of launches (first skipped), in run order.
import csv, sys, statistics

path, n, nb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = [r for r in csv.DictReader(open(path)) if r.get("DEVICE KERNEL DURATION [ns]", "").strip()]
for i in range(nb):
    b = rows[i * n : (i + 1) * n][1:]
    if b:
        ks = [float(r["DEVICE KERNEL DURATION [ns]"]) for r in b]
        print(
            f"block{i}: median={statistics.median(ks):.0f} all={[int(x) for x in ks]} cores={b[0].get('CORE COUNT','')}"
        )
