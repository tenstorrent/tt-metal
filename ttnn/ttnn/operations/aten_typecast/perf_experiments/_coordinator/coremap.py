"""Per-core maps (Perf 2): coremap.py [device_log] — for every op in the log, each core's kernel start and end (ns,
relative to the op's first start) and the NCRISC / BRISC kernel ends, laid out by physical (x, y)."""
import csv, sys
from collections import defaultdict

dev = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
f = open(dev)
hdr = f.readline()
freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
rd = csv.reader(f)
next(rd)
st, en, order = defaultdict(dict), defaultdict(dict), []
for r in rd:
    op = r[7].strip()
    if op not in order:
        order.append(op)
    core, risc, name, typ, t = (int(r[1]), int(r[2])), r[3].strip(), r[10].strip(), r[11].strip(), int(r[5])
    if name.endswith("-KERNEL"):
        (st if typ == "ZONE_START" else en)[op][(core, risc)] = t
for op in order:
    s, e = defaultdict(lambda: 10**30), defaultdict(int)
    for (c, risc), t in st[op].items():
        s[c] = min(s[c], t)
    ends = {}
    for (c, risc), t in en[op].items():
        e[c] = max(e[c], t)
        ends[(c, risc)] = t
    g = min(s.values())
    xs = sorted(set(c[0] for c in s))
    ys = sorted(set(c[1] for c in s))
    for title, val in (
        ("start", lambda c: s[c]),
        ("NCRISC end", lambda c: ends.get((c, "NCRISC"), 0)),
        ("BRISC end", lambda c: ends.get((c, "BRISC"), 0)),
    ):
        print(f"op {op} {title} (ns after the op's first start), physical x = {xs}")
        for y in ys:
            print(
                f"y={y:2d} "
                + " ".join(f"{(val((x, y)) - g) / freq * 1000:6.0f}" if (x, y) in s else "     ." for x in xs)
            )
