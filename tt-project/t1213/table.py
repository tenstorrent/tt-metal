#!/usr/bin/env python3
"""table.py: TABLE.txt lines from work/cad.jsonl (task 1213)."""
import json
rows = [json.loads(l[4:]) for l in open("work/cad.jsonl") if l.startswith("CAD ")]


def read(r):
    if min(r["samples"]) < 4:
        return "too few"
    if r["R"] < 0.5:
        return "uneven" if r["R"] <= 0.8 * min(r["R7"], r["R9"]) else "uneven, not period 8"
    return "even" if r["R"] > 0.7 else "in between"


print("%-18s %4s %3s %6s  %-48s %5s %5s %5s  %-9s %s" % ("clip", "fr", "grp", "median", "median of d by n mod 8 (0..7)", "R", "R7", "R9", "low at", "reading"))
for r in rows:
    print("%-18s %4d %3d %6.2f  %-48s %5.2f %5.2f %5.2f  %-9s %s" % (r["name"], r["frames"], r["groups"], r["median"],
          " ".join("%5.2f" % b for b in r["by_mod8"]), r["R"], r["R7"], r["R9"], ",".join(str(i) for i in r["low"]), read(r)))
