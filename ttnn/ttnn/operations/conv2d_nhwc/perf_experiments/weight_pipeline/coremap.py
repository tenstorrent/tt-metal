"""coremap.py log.csv zone [START|END]: per-core grid of a zone's last START/END time (us from first kernel start), last run."""
import csv, sys

f = open(sys.argv[1])
f.readline()
rows = list(csv.reader(f))
h = [x.strip() for x in rows[0]]
ix = {k: i for i, k in enumerate(h)}
rows = rows[1:]
last = max(int(r[ix["run host ID"]]) for r in rows)
rows = [r for r in rows if int(r[ix["run host ID"]]) == last]
t0 = min(int(r[ix["time[cycles since reset]"]]) for r in rows)
typ = "ZONE_" + (sys.argv[3] if len(sys.argv) > 3 else "END")
e = {}
for r in rows:
    if r[ix["zone name"]].strip() == sys.argv[2] and r[ix["type"]].strip() == typ:
        e[(int(r[ix["core_x"]]), int(r[ix["core_y"]]))] = (int(r[ix["time[cycles since reset]"]]) - t0) / 1350
xs = sorted({c[0] for c in e})
for y in sorted({c[1] for c in e}):
    print(y, " ".join(f"{x}:{e[(x, y)]:5.1f}" for x in xs if (x, y) in e))
