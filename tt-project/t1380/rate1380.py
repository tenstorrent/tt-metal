#!/usr/bin/env python3
"""Task 1380: post the `RATE:` line of the 22:19 PST 12-05 order once the three scoring calls of score1380e.sh
have their exabox job ids (or after 12 minutes with what is there). Model-free; run detached. --print: no note."""
import re
import subprocess
import sys
import time

R = "/home/smarton/fasth3/tt-metal"
BT = "/home/smarton/fasth3/private/blur-textonly"
SHAPES = ("st31", "st4", "ero4")
# when each node's queue is free for the next job (PST, minutes of 12-05 after 22:00): bh-glx-110-a08u14 runs
# st31's job from 22:24; bh-glx-110-a02u14 runs task 1388's job 259312 until 22:34 at the latest. A job runs
# about 24 min (1390 s a clip with up to 6 at once), and the rows are posted within 2 min of its end.
FREE = {"bh-glx-110-a08u14": 24, "bh-glx-110-a02u14": 34}


def job(shape):
    try:
        m = re.search(r"exabox job=(\d+) node=(\S+) time=(\d+) min for (\d+) clip", open("%s/%s/vb/score-dd3.log" % (BT, shape)).read())
    except OSError:
        m = None
    return m.groups() if m else None


def scored(shape):
    n = 0
    for line in open(BT + "/shapes-dd.txt"):
        f = line.split()
        if len(f) == 4 and "/%s/clips/" % shape in f[0]:
            try:
                n += any(l.startswith("VB ") for l in open(f[3], errors="replace"))
            except OSError:
                pass
    return n


def main():
    end = time.time() + 720
    while time.time() < end and not all(job(s) for s in SHAPES) and "--print" not in sys.argv:
        time.sleep(10)
    free, parts, when = dict(FREE), [], []
    for s in sorted(SHAPES, key=lambda s: int(job(s)[0]) if job(s) else 10 ** 9):  # in submit order
        j = job(s)
        if not j:
            parts.append("%s no job yet" % s)
            continue
        t = free.get(j[1], 34) + 24
        free[j[1]] = t
        parts.append("%s job %s on %s, %s clips, %s min" % (s, j[0], j[1], j[3], j[2]))
        when.append("%s about %d:%02d" % (s, 22 + (t + 2) // 60, (t + 2) % 60))
    text = ("RATE: 13 unscored motion clips resubmitted 22:21 PST 12-05 as one list a shape through fasth3-score --exabox --list: "
            + "; ".join(parts) + ". Two nodes usable (bh-glx-120-a06u08 is drained), so lists of up to 5 instead of 3: a clip takes about "
            "1390 s with up to 6 at once, 1723-1757 s with 16 at once (job 259306 stopped 13 clips at 1757 s of its 30 min). Scores now: "
            + ", ".join("%s %d/6" % (s, scored(s)) for s in SHAPES) + ", console 3/3. Expected rows PST: " + ", ".join(when)
            + ". Post job t1380post3 sends each shape's ROWS motion note and its reply to sulphur the minute its 6 scores are in.")
    print(text[:900])
    if "--print" in sys.argv:
        return 0
    return subprocess.run([R + "/tt-project/harness/bin/ttp", "note", text[:900]], cwd=R).returncode


sys.exit(main())
