#!/usr/bin/env python3
"""compare.py <proof dir> <driver state dir>: blx04's VB rows (blx04-rows.txt) against the rows the exabox
route wrote (<tag>.log), plus the job lines of driver.out and the node-side part times. Exit 0 when every
clip has both rows and no score differs by more than 0.005."""
import glob
import json
import os
import re
import sys

P, S = sys.argv[1], sys.argv[2]
TOL = 0.005


def row(path):
    try:
        for line in open(path, errors="replace"):
            if line.startswith("VB "):
                return line.strip()
    except OSError:
        pass
    return None


base = [l.strip() for l in open(os.path.join(P, "blx04-rows.txt")) if l.startswith("VB ")]
worst, missing, body = 0.0, 0, []
for b in base:
    jb = json.loads(b[3:])
    e = row(os.path.join(P, jb["tag"] + ".log"))
    body += ["", "blx04:  " + b, "exabox: " + (e or "no row")]
    if not e:
        missing += 1
        continue
    je = json.loads(e[3:])
    d = max(abs(jb[k] - je.get(k, 9)) for k in jb if k != "tag")
    worst = max(worst, d)
    body.append("largest difference: %.2e" % d)
jobs = re.findall(r"exabox job=(\d+) node=(\S+) time=(\d+) min for (\d+) clip", open(os.path.join(P, "driver.out"), errors="replace").read())
ok = not missing and worst <= TOL and bool(jobs)
print("%s: %d of %d clips have both rows, largest score difference %.2e (limit %g); Slurm job(s) %s"
      % ("PASS" if ok else "FAIL", len(base) - missing, len(base), worst, TOL,
         ", ".join("%s on %s (%s min asked)" % j[:3] for j in jobs) or "none"))
print("\n".join(body))
for j in jobs:
    for f in glob.glob(os.path.join(S, "*", "b*", "job-%s.out" % j[0])):
        print("\nnode side, job %s (%s):" % (j[0], f))
        print("".join(l for l in open(f, errors="replace") if l.startswith(("[score]", "SCORE_DONE"))).rstrip())
sys.exit(0 if ok else 1)
