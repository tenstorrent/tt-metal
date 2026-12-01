"""Per-core zone timeline (us from the earliest kernel start): timeline.py <device csv> x,y [x,y ...]"""
import csv, sys

f = sys.argv[1]
want = [tuple(int(v) for v in a.split(",")) for a in sys.argv[2:]]
with open(f) as fh:
    hdr = fh.readline()
    freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.reader(fh))
ix = {c.strip(): i for i, c in enumerate(rows[0])}
ev = []
t0 = None
op = {}
for r in rows[1:]:
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc = r[ix["RISC processor type"]].strip()
    z = r[ix["zone name"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    ty = r[ix["type"]].strip()
    if z.endswith("-FW") or z.endswith("-KERNEL"):
        if ty == "ZONE_START" and z.endswith("-KERNEL"):
            t0 = t if t0 is None else min(t0, t)
        continue
    if core not in want or risc in ("TRISC_0", "TRISC_2"):
        continue
    k = (core, risc, z)
    if ty == "ZONE_START":
        op.setdefault(k, []).append(t)
    elif ty == "ZONE_END" and op.get(k):
        s = op[k].pop()
        ev.append((core, s, t, risc, z))
for c in want:
    print("==", c)
    for core, s, t, risc, z in sorted(e for e in ev if e[0] == c):
        if z in ("writer_unit", "reader_unit"):
            continue
        print(f"  {(s - t0) / freq:8.2f} {(t - t0) / freq:8.2f} {(t - s) / freq:7.2f} {risc:7s} {z}")
