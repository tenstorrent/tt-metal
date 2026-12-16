#!/usr/bin/env python3
"""CPU rescore rows of task 1971: python3 cpurows1971.py [cell ...]

Reads the 'VB ' lines of /home/smarton/fasth3/data/t1971/score/cpu{n,f,m}-<cell>-<side>-s<seed>.log and prints, per cell
and dimension, off and on means, off's seed SD, the bar (off's mean minus off's seed SD) and pass or MISS; a cell whose
clips are not all scored yet is printed with the seeds it has. Cells <cell> and <cell>n are also joined as nine seeds.
"""
import glob, json, re, statistics as st, sys

S = "/home/smarton/fasth3/data/t1971/score"
rows = {}
for f in sorted(glob.glob(S + "/cpu[nfm]-*.log")):
    m = re.search(r"cpu[nfm]-(\w+?)-(off|on)-s(\d+)\.log$", f)
    if not m:
        continue
    for line in open(f):
        if line.startswith("VB "):
            for k, v in json.loads(line[3:]).items():
                if isinstance(v, float):
                    rows.setdefault((m[1], k), {}).setdefault(m[2], {})[int(m[3])] = v
for (c, k), s in list(rows.items()):
    if c.endswith("n") and (c[:-1], k) in rows:
        j = rows.setdefault((c[:-1] + " nine seeds", k), {})
        for side in ("off", "on"):
            j[side] = {**rows[(c[:-1], k)].get(side, {}), **s.get(side, {})}
for (c, k), s in sorted(rows.items()):
    if sys.argv[1:] and c.split()[0].rstrip("n") not in [a.rstrip("n") for a in sys.argv[1:]]:
        continue
    off, on = s.get("off", {}), s.get("on", {})
    if sorted(off) == sorted(on) and len(off) >= 3:
        mo, mn, sd = st.mean(off.values()), st.mean(on.values()), st.stdev(off.values())
        per = " ".join("%d:%.4f/%.4f" % (x, off[x], on[x]) for x in sorted(off))
        print("%s %s seeds %s: off %.5f on %.5f | off's SD %.5f bar %.5f | %s | %s"
              % (c, k, "%d-%d" % (min(off), max(off)), mo, mn, sd, mo - sd, "pass" if mn >= mo - sd else "MISS", per))
    else:
        print("%s %s: not complete, off %s on %s" % (c, k, sorted(off), sorted(on)))
