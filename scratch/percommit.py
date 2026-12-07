#!/usr/bin/env python3
"""Per code commit of <head> that `git cherry origin/ltx-rt` marks '+': how many of its added lines the tip's files hold.

Read-only.  A rough line-content count (stripped, non-blank lines; notes paths left out), to tell an earlier copy of
landed work from a change that is really off ltx-rt.  Usage: percommit.py <head>...
"""
import re
import subprocess
import sys

TIP = "origin/ltx-rt"
NOTES = re.compile(r"^(tmp/|tt-project/|scratch/|READY_[^/]*[.]md$)|(^|/)NOTES[.]md$")


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, errors="replace").stdout


tip_files = {}


def tip_lines(path):
    if path not in tip_files:
        tip_files[path] = {l.strip() for l in git("show", f"{TIP}:{path}").splitlines()}
    return tip_files[path]


for head in sys.argv[1:]:
    print(f"== {head}")
    for row in git("cherry", TIP, head).splitlines():
        sign, c = row.split()
        if sign != "+":
            continue
        held = total = 0
        path = None
        for line in git("show", "--no-renames", "--format=", "-U0", c).splitlines():
            if line.startswith("+++ "):
                path = line[6:] if line.startswith("+++ b/") else None
                continue
            if path is None or NOTES.search(path) or not line.startswith("+") or line.startswith("+++"):
                continue
            text = line[1:].strip()
            if not text:
                continue
            total += 1
            held += text in tip_lines(path)
        if not total:
            continue
        subj = git("log", "-1", "--format=%s", c).strip()
        same = git("log", "--format=%h", "-1", "-F", f"--grep={subj}", TIP).strip()
        print(f"  {c[:12]} held {held:4d} of {total:4d}  same-subject:{same or 'none':13s} {subj[:120]}")
