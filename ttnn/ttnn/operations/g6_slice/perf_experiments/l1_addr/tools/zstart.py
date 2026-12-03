"""zstart.py <csv>: per launch, spread of kernel start times across cores (NCRISC-KERNEL start max-min), and the
span first kernel start -> last kernel end (ns @1350)."""
import csv, sys, collections

lines = open(sys.argv[1]).read().splitlines()[1:]
rows = list(csv.reader(lines))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
st = collections.defaultdict(list)
en = collections.defaultdict(list)
for r in rows[1:]:
    z = r[ix["zone name"]].strip()
    run = int(r[ix["run host ID"]].strip())
    t = int(r[ix["time[cycles since reset]"]])
    if z.endswith("-KERNEL"):
        (st if r[ix["type"]].strip() == "ZONE_START" else en)[run].append(t)
for run in sorted(st):
    print(
        f"launch {run}: start spread={(max(st[run])-min(st[run]))/1.35:6.0f} ns  span={(max(en[run])-min(st[run]))/1.35:6.0f} ns"
    )
