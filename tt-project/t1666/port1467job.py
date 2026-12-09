#!/usr/bin/env python3
"""job1467.sh (task 1467's broker job script, yyz2-d35u08) without a SIGKILL of its own: `timeout` loses `-k 25`, so it
sends SIGTERM only (the task script it runs, arm1526d.sh or flashtask1467.sh, turns that into the driver's stop file),
and what the command left behind gets SIGTERM and a report, no SIGKILL. Checked with `bash -n` only: no dry harness
fits this script and task 1666 may run no device job.
usage: port1467job.py <in> <out>"""
import sys
from pathlib import Path

s = Path(sys.argv[1]).read_text()
subs = (
    ("timeout --preserve-status -s TERM -k 25 $((left - 35))", "timeout --preserve-status -s TERM $((left - 35))", 2),
    ("# the command stops by itself 60 s before the end; TERM 35 s before it, KILL 10 s before it\n",
     "# the command stops by itself 60 s before the end; TERM 35 s before it. No KILL from this script (stop path of commit\n"
     "# 610bb9728a6a, t1666): a driver that holds the device closes it itself, and only the broker's own limit ends the job.\n", 1),
    ("reap() {  # TERM to each pid left (by pid, never to a process group), KILL to what is still there some seconds later\n",
     "reap() {  # TERM to each pid left (by pid, never to a process group); what is still there some seconds later is named, never killed\n", 1),
    ('  kill -KILL $L 2> /dev/null; sleep 1\n  L=$(grp_left); [ -z "$L" ] || say "still there after KILL: $(echo $L)"\n',
     '  say "still there $lim s after TERM, no KILL from here (it may hold the device): $(echo $L)"\n', 1),
)
for old, new, k in subs:
    if s.count(old) != k:
        sys.exit(f"port1467job: NOT written, anchor there {s.count(old)} time(s), not {k}: {old[:70]!r}")
    s = s.replace(old, new)
Path(sys.argv[2]).write_text(s)
print(f"port1467job: written {sys.argv[2]}")
