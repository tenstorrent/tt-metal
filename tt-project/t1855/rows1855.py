#!/usr/bin/env python3
# tt-project/t1855/rows1855.py <tt-project folder>: the device rows of task 1855's trial list (the broker route)
# beside the CPU rows and the device rows of task 1758's table (tt-project/t1758/table.txt), and the job's lines.
import glob, json, re, sys

root = sys.argv[1]
old = {}
for l in open(root + "/t1758/table.txt"):
    f = [x.strip() for x in l.split("|")]
    try:
        old[(f[0], f[1])] = (float(f[2]), float(f[3]), f[8])
    except (ValueError, IndexError):
        pass
print("clip | dimension | CPU (task 1758) | device, direct (task 1758) | device, broker route (task 1855) | new - CPU | new - old device | tolerance | inside?")
for r in sorted(glob.glob(root + "/state/fasth3-score/device/t1855-trial*/tt-run1.json")):
    clips = json.load(open(r))["clips"]
    for c in sorted(clips):
        for d, v in sorted(clips[c]["dims"].items()):
            k, v = (c, d.split("_")[0]), v.get("value")
            if k not in old or v is None:
                print(f"{c} | {d} | no row on record | - | {v} | - | - | - | -")
                continue
            a, b, tol = old[k]
            try:
                ok = "inside" if abs(v - a) <= float(tol) else "OUTSIDE"
            except ValueError:
                ok = "-"
            print(f"{c} | {k[1]} | {a:.6f} | {b:.6f} | {v:.6f} | {v - a:+.6f} | {v - b:+.6f} | {tol} | {ok}")
for s in sorted(glob.glob(root + "/state/fasth3-score/device/t1855-trial*/send-*.log")):
    for l in open(s, errors="replace"):
        if re.search(r"RC \d+ SECONDS|ended rc|clock at the start|JOB \d+", l):
            print(s.rsplit("/", 1)[1] + ": " + l.strip()[:400])
