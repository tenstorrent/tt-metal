#!/usr/bin/env python3
"""Per code commit of <head> that `git cherry origin/ltx-rt` marks '+': how many of its added lines the tip's files hold.

Read-only.  A rough line-content count (stripped, non-blank lines; notes paths left out), to tell an earlier copy of
landed work from a change that is really off ltx-rt.  Usage: percommit.py <head>...
"""
import functools
import sys

from reflib import NOTES, TIP, git_proc


def git_out(*a):
    return git_proc(*a, errors="replace").stdout


@functools.lru_cache(maxsize=None)
def tip_lines(path):
    return {l.strip() for l in git_out("show", f"{TIP}:{path}").splitlines()}


def held_of(commit):
    """(held, total) over the commit's added code lines: held ones are lines of the same file at the tip."""
    held = total = 0
    path = None
    for line in git_out("show", "--no-renames", "--format=", "-U0", commit).splitlines():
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
    return held, total


def main():
    for head in sys.argv[1:]:
        print(f"== {head}")
        for row in git_out("cherry", TIP, head).splitlines():
            sign, c = row.split()
            if sign != "+":
                continue
            held, total = held_of(c)
            if not total:
                continue
            subj = git_out("log", "-1", "--format=%s", c).strip()
            same = git_out("log", "--format=%h", "-1", "-F", f"--grep={subj}", TIP).strip()
            print(f"  {c[:12]} held {held:4d} of {total:4d}  same-subject:{same or 'none':13s} {subj[:120]}")


main()
