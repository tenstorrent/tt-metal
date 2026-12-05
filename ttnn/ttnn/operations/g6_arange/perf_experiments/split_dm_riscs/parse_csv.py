import csv, sys, os

rows = list(csv.DictReader(open(sys.argv[1])))
runs = [r for r in os.environ.get("G6_SPLIT_RUNS", "").split(",") if r]
g = [r for r in rows if "generic" in r["OP CODE"].lower()]
for i, r in enumerate(g):
    print(runs[i] if i < len(runs) else "?", r["DEVICE KERNEL DURATION [ns]"])
