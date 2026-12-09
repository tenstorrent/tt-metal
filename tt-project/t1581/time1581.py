#!/usr/bin/env python3
"""time1581.py: task 1581's timing read (CPU only; reads the clip records and run.log the driver kept).

Arm P (label flashsol125, blx04 job 339) against dense D (label flashq256_10, task 1510's job 135), request
ex4s-n243-f6-e, seeds 44, 42, 43. Uses time1573.py's record conversion and fasth3_ab.py's split, with the six
forwards as two stages (forwards 1-2, forwards 3-6) so the arm's dense first forwards are not read as set-up.
Writes <private>/sol-tau125/SECONDS-flashsol125-vs-flashq256_10.txt and tt-project/t1581/times1581.jsonl.
"""
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

os.environ["T1526_ROOT"] = "/home/smarton/fasth3/data/t1581"
os.environ["T1573_TOKEN"] = "ex4s-n243-f6-e"
os.environ["T1573_ARMS"] = "D:flashq256_10:0,P:flashsol125:0"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1573"))
import time1573 as T  # noqa: E402

ab = T.fasth3_ab
OUT = Path("/home/smarton/fasth3/private/flash/sol-tau125/SECONDS-flashsol125-vs-flashq256_10.txt")
ARMS = [("D", "flashq256_10"), ("P", "flashsol125")]
lines, recs = [], {}
for arm, label in ARMS:
    rs, _ = T.arm_records(label)
    for r in rs:
        r["stage_steps"] = [2, 4]
        r["arm"] = arm
    recs[arm] = rs
say = lines.append
say("task 1581: Flash 10 s first + last (ex4s-n243-f6-e), 6 forwards, blx04")
say("D = dense (flashq256_10, job %s); P = Sol tau 1.25, forwards 1-2 dense, blocks 0,1,45,46 of 47 dense (flashsol125, job %s)"
    % (recs["D"][0]["job"], recs["P"][0]["job"]))
say("")
say("%-4s %-5s %7s %7s %7s  %-42s %6s %6s %6s %6s %5s" % ("arm", "seed", "call", "set-up", "fwds", "forwards 1..6 (s)", "dec", "dev", "join", "d.oth", "load"))
rows = {}
for arm, _ in ARMS:
    for r in recs[arm]:
        if r["kind"] != "timed":
            say("%-4s %-5s %7.3f  (untimed first clip of the process)" % (arm, "w%d" % r["seed"], r["wall_s"]))
            continue
        p = ab.split(r)
        se = r["step_end_s"]
        f = [se[0]] + [se[i] - se[i - 1] for i in range(1, len(se))]
        rows[(arm, r["seed"])] = dict(p, call=r["wall_s"], f=f, noise=r["noise"])
        say("%-4s %-5d %7.3f %7.3f %7.3f  %-42s %6.3f %6.3f %6.3f %6.3f %5s" % (
            arm, r["seed"], r["wall_s"], p["set-up"], p["forwards"], " ".join("%.3f" % x for x in f),
            r["sections_s"]["vae"], p["decode device"], p["decode joining"], p["decode other"], r["load1"]))
say("")
say("pairs (P minus D, same start noise):")
tot = []
for s in T.SEEDS:
    d, p = rows[("D", s)], rows[("P", s)]
    same = d["noise"] == p["noise"] and bool(d["noise"])
    keys = [k for k in d if k not in ("call", "f", "noise")]
    say("  seed %d: call %+.3f s (%.3f -> %.3f); noise equal %s; " % (s, p["call"] - d["call"], d["call"], p["call"], same)
        + ", ".join("%s %+.3f" % (k, p[k] - d[k]) for k in keys))
    tot.append(p["call"] - d["call"])
    say("          sparse forwards 3-6: %.3f s each against %.3f s dense (%.3f s less each)" % (
        statistics.mean(p["f"][2:]), statistics.mean(d["f"][2:]), statistics.mean(d["f"][2:]) - statistics.mean(p["f"][2:])))
say("  three-seed mean: call %+.3f s; D %.3f s, P %.3f s" % (
    statistics.mean(tot), statistics.mean(rows[("D", s)]["call"] for s in T.SEEDS), statistics.mean(rows[("P", s)]["call"] for s in T.SEEDS)))
say("")
js = HERE / "times1581.jsonl"
js.write_text("".join(json.dumps(r) + "\n" for arm, _ in ARMS for r in recs[arm]))
tool = str(HERE / "fasth3_ab.py")
t = subprocess.run([sys.executable, tool, "table", str(js)], capture_output=True, text=True)
say("fasth3_ab.py table (steady clips only: it leaves out each process's first two clips, so seeds 42 and 43):")
lines += ["  " + x for x in (t.stdout + t.stderr).splitlines()]
rc = subprocess.run([sys.executable, tool, "table", str(js), "--reconcile", "D", "P", "forwards"], capture_output=True, text=True)
rr = subprocess.run([str(T.BIN / "fasth3-reconcile")], input=rc.stdout, capture_output=True, text=True)
say("")
say("fasth3-reconcile (D -> P, changed part: forwards), exit %d:" % rr.returncode)
lines += ["  " + x for x in (rr.stdout + rr.stderr).splitlines()]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
