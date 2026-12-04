#!/usr/bin/env python3
"""percore.py - per-variant, per-core-class kernel times from one ab_r5.sh run's device profile log.

    percore.py <logs/tag_case.log> [--launches 12] [--zones]

Reads the variant names (AB_VARIANT lines) from the run log and the device log path from the
matching .devpath file. Programs are ordered by first kernel start and cut into blocks of
`launches` (variants in run order, then stock); launch 1 of each block is skipped.
Per variant and per core class (parity of logical x + y: 0 = reader NoC0 / writer NoC1 under the
checkerboard, 1 = swapped), the median over launches of:
    span   max over the class's cores of (RISC kernel end - program's first kernel start)
    med    median over the class's cores of the same
for NCRISC (reader) and BRISC (writer). With --zones, per (RISC, zone) the median over the class's
cores of the per-core total cycles (zone pairs summed, sum zones as recorded).
All in cycles (1350 MHz).
"""
import argparse
import re
import statistics
import sys
from collections import defaultdict

TENSIX_Y0 = 2


def read(path):
    rows = []
    with open(path) as handle:
        handle.readline()
        handle.readline()
        for line in handle:
            f = line.rstrip("\n").split(",", 14)
            if len(f) < 12:
                continue
            rows.append(
                (
                    int(f[1]),
                    int(f[2]),
                    f[3].strip(),
                    int(f[5]),
                    int(f[6]) if f[6].strip() else 0,
                    int(f[7]) if f[7].strip() else 0,
                    f[10].strip(),
                    f[11].strip(),
                )
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--launches", type=int, default=12)
    ap.add_argument("--zones", action="store_true")
    ap.add_argument(
        "--grid", action="append", default=[], help="variant name: per-core map of RISC end (median over launches)"
    )
    ap.add_argument("--risc", default="BRISC")
    args = ap.parse_args()
    text = open(args.log, errors="replace").read()
    names = re.findall(r"^AB_VARIANT (\S+)", text, re.M)
    dev = open(args.log[: -len(".log")] + ".devpath").read().strip()
    rows = read(dev)
    programs = defaultdict(list)
    for r in rows:
        programs[r[5]].append(r)
    xs = sorted({r[0] for r in rows if r[1] >= TENSIX_Y0 and r[0] not in (0, 9)})
    order = sorted(programs, key=lambda k: min(r[3] for r in programs[k]))
    n = args.launches
    if len(order) != n * len(names):
        print(f"programs {len(order)} != {n} x {len(names)} variants", file=sys.stderr)
    for v, name in enumerate(names):
        block = order[v * n : (v + 1) * n][1:]
        acc = defaultdict(list)  # (cls, risc, stat) -> per-launch values
        gridacc = defaultdict(list)
        zacc = defaultdict(list)
        for pid in block:
            prow = programs[pid]
            starts, ends = {}, {}
            zstart = {}
            ztot = defaultdict(int)
            for x, y, risc, cyc, data, _, zone, typ in prow:
                key = (x, y, risc)
                if zone.endswith("-KERNEL"):
                    if typ == "ZONE_START":
                        starts[key] = cyc
                    elif typ == "ZONE_END":
                        ends[key] = cyc
                elif args.zones and not zone.endswith("-FW"):
                    if typ == "ZONE_START":
                        zstart[(key, zone)] = cyc
                    elif typ == "ZONE_END" and (key, zone) in zstart:
                        ztot[(key, zone)] += cyc - zstart.pop((key, zone))
                    elif typ == "ZONE_TOTAL":
                        ztot[(key, zone)] += data
            if not starts:
                continue
            t0 = min(starts.values())
            by = defaultdict(list)
            for key, end in ends.items():
                x, y, risc = key
                if x not in xs:
                    continue
                cls = (xs.index(x) + (y - TENSIX_Y0)) % 2
                by[(cls, risc)].append(end - t0)
                if risc == args.risc:
                    gridacc[(xs.index(x), y - TENSIX_Y0)].append(end - t0)
            for (cls, risc), vals in by.items():
                acc[(cls, risc, "span")].append(max(vals))
                acc[(cls, risc, "med")].append(statistics.median(vals))
                acc[(cls, risc, "n")].append(len(vals))
            if args.zones:
                zby = defaultdict(list)
                for ((x, y, risc), zone), tot in ztot.items():
                    if x not in xs:
                        continue
                    cls = (xs.index(x) + (y - TENSIX_Y0)) % 2
                    zby[(cls, risc, zone)].append(tot)
                for k, vals in zby.items():
                    zacc[k].append(statistics.median(vals))
        line = [f"{name:<16}"]
        for risc in ("NCRISC", "BRISC"):
            for cls in (0, 1):
                if (cls, risc, "span") in acc:
                    line.append(
                        f"{risc[:2]}{cls} n={int(statistics.median(acc[(cls, risc, 'n')]))} "
                        f"med={statistics.median(acc[(cls, risc, 'med')]):.0f} max={statistics.median(acc[(cls, risc, 'span')]):.0f}"
                    )
        print(" | ".join(line))
        if name in args.grid:
            gx = max(k[0] for k in gridacc) + 1
            gy = max(k[1] for k in gridacc) + 1
            print(f"    {args.risc} end per core (cycles/100), logical x across, y down")
            for yy in range(gy):
                cells = []
                for xx in range(gx):
                    v = gridacc.get((xx, yy))
                    cells.append(f"{statistics.median(v) / 100:5.0f}" if v else "    .")
                print("    " + " ".join(cells))
        if args.zones:
            for k in sorted(zacc):
                print(f"    cls{k[0]} {k[1]:<7} {k[2]:<28} {statistics.median(zacc[k]):>9.0f}")


if __name__ == "__main__":
    main()
