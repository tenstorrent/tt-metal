#!/usr/bin/env python3
"""plan1689.py <out dir> <state file> [--cases]: the next job of task 1689's chain, read from the chain's state file.

Prints `ARM SKIP CLIPS EST CNEED` (`-` = empty) or `DONE <why>`. With --cases: how many of the two arms have a state
line (the wake probe). Order: TOP (69 tables bound, every warm stage skipped, the clip `top`, 150 s at least for it),
then WARM (18 tables, vae skipped, the prompt warm, the audio decoder warm when 150 s are left, the trace capture).
WARM is planned once the state file has a `TOP-<n> rc=<rc>` line, whatever the rc. No arm is planned twice; two device
jobs at most. The out dir is not read: the plan depends on the state file only.
"""
import re
import sys
from pathlib import Path

OUT, STATE = Path(sys.argv[1]), Path(sys.argv[2])
MAXJOBS = 2
JOBS = (("TOP", "all", "top", "-", "150"), ("WARM", "vae", "-", "audio=150", "-"))


def ran():
    """arm -> the rc of its job, and the number of job lines in the state file"""
    d, n = {}, 0
    if STATE.exists():
        for line in STATE.read_text().splitlines():
            m = re.match(r"^(TOP|WARM)-[0-9]+ rc=(-?[0-9]+)$", line.strip())
            if m:
                d[m.group(1)] = int(m.group(2))
                n += 1
    return d, n


def plan():
    R, n = ran()
    for job in JOBS:
        if job[0] not in R:
            if n >= MAXJOBS:
                return len(R), f"DONE {n} jobs used; not run: {job[0]}"
            return len(R), " ".join(job)
    return len(R), "DONE both jobs ran"


if __name__ == "__main__":
    cases, line = plan()
    print(cases if "--cases" in sys.argv[3:] else line)
