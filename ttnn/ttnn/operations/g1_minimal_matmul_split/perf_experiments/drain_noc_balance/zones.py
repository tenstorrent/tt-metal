"""Per-core drain timeline from generated/profiler/.logs/profile_log_device.csv (host-side CSV parsing only).

Usage: python3 zones.py [csv] [--grid]
Per core (virtual x, y): block-1 writes (first..last wr_write of the first 6), last block (writer wr_write span,
reader rd_tail_write span), core end (max ZONE_END of any kernel zone), all in us from the earliest kernel start.
"""

import csv
import sys
from collections import defaultdict

path = (
    sys.argv[1]
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-")
    else "generated/profiler/.logs/profile_log_device.csv"
)
FREQ = 1350.0
RUN = None  # --run=<run host ID> (default: every run in the log; pass one when the log holds several ops)
for a in sys.argv:
    if a.startswith("--run="):
        RUN = a.split("=", 1)[1]
z = defaultdict(list)  # (x, y, risc, name) -> [(start, end)]
open_ = {}
t0 = None
kend = defaultdict(int)
with open(path) as f:
    f.readline()
    r = csv.reader(f)
    hdr = [h.strip() for h in next(r)]
    for row in r:
        row = [c.strip() for c in row]
        x, y, risc, t, name, typ = int(row[1]), int(row[2]), row[3], int(row[5]), row[10], row[11]
        if RUN is not None and row[7] != RUN:
            continue
        if name.endswith("-KERNEL"):
            if typ == "ZONE_START":
                t0 = t if t0 is None else min(t0, t)
            else:
                kend[(x, y)] = max(kend[(x, y)], t)
            continue
        k = (x, y, risc, name)
        if typ == "ZONE_START":
            open_[k] = t
        elif typ == "ZONE_END" and k in open_:
            z[k].append((open_.pop(k), t))

us = lambda c: (c - t0) / FREQ
cores = sorted({(k[0], k[1]) for k in z})
rows = []
for c in cores:
    ww = sorted(z.get((c[0], c[1], "BRISC", "wr_write"), []))
    rt = z.get((c[0], c[1], "NCRISC", "rd_tail_write"), [])
    wo = sorted(z.get((c[0], c[1], "BRISC", "wr_wait_out"), []))
    nb = len(ww) // 2 if len(ww) >= 2 else len(ww)
    b1 = ww[:nb]
    bl = ww[nb:]
    rows.append(
        dict(
            core=c,
            b1s=us(b1[0][0]) if b1 else -1,
            b1e=us(b1[-1][1]) if b1 else -1,
            ls=us(bl[0][0]) if bl else -1,
            le=us(bl[-1][1]) if bl else -1,
            rts=us(rt[-1][0]) if rt else -1,
            rte=us(rt[-1][1]) if rt else -1,
            end=us(kend[c]),
            nww=len(ww),
        )
    )
print(f"{'core':>8} {'b1s':>7} {'b1e':>7} {'b1dur':>6} {'last_s':>7} {'wr_e':>7} {'rd_e':>7} {'end':>7} {'drain':>6}")
for d in rows:
    print(
        f"{str(d['core']):>8} {d['b1s']:7.1f} {d['b1e']:7.1f} {d['b1e'] - d['b1s']:6.1f} {d['ls']:7.1f} {d['le']:7.1f}"
        f" {d['rte']:7.1f} {d['end']:7.1f} {d['end'] - d['ls']:6.1f}"
    )
ends = [d["end"] for d in rows]
dr = [d["end"] - d["ls"] for d in rows if d["ls"] > 0]
b1 = [d["b1e"] - d["b1s"] for d in rows if d["b1s"] > 0]
print(
    f"cores {len(rows)}  end min/max {min(ends):.1f}/{max(ends):.1f}  last-drain min/med/max {min(dr):.1f}/{sorted(dr)[len(dr)//2]:.1f}/{max(dr):.1f}"
    f"  last_s min/max {min(d['ls'] for d in rows):.1f}/{max(d['ls'] for d in rows):.1f}"
    f"  b1 drain min/med/max {min(b1):.1f}/{sorted(b1)[len(b1)//2]:.1f}/{max(b1):.1f}"
)
if "--grid" in sys.argv:
    xs = sorted({c[0] for c in cores})
    ys = sorted({c[1] for c in cores})
    for key, lab in (
        ("drain", "last drain (end - last_s)"),
        ("rd", "reader tail end - last_s"),
        ("wr", "writer last wr_write end - last_s"),
        ("b1", "block-1 write span"),
    ):
        print(lab)
        print("   y\\x " + " ".join(f"{x:5d}" for x in xs))
        m = {d["core"]: d for d in rows}
        for y in ys:
            cells = []
            for x in xs:
                d = m.get((x, y))
                if d is None:
                    cells.append("    .")
                    continue
                v = {
                    "drain": d["end"] - d["ls"],
                    "rd": d["rte"] - d["ls"],
                    "wr": d["le"] - d["ls"],
                    "b1": d["b1e"] - d["b1s"],
                }[key]
                cells.append(f"{v:5.0f}")
            print(f"{y:6d} " + " ".join(cells))
