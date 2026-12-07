#!/usr/bin/env python3
"""Read-only copy of ttp landed's `_holds_part` rule: how many of a head's own added lines a commit holds.
usage: holds.py <head> <sha> [<sha>...]   prints held/added per sha and per file for the first sha."""
import fnmatch
import subprocess
import sys

BOOK = (":!*.changeset/*", ":!*plugin.json", ":!*/__init__.py", ":!*smoke.txt")
EXCL = ["tmp", "tt-project", "NOTES.md", "*/NOTES.md", "READY_*.md", "scratch"]


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout


def match(f, g):
    return f == g or f.startswith(g + "/") or fnmatch.fnmatchcase(f, g)


def holds(head, sha, per_file=False):
    mb = git("merge-base", head, sha).strip()
    added = held = 0
    rows = []
    for f in git("diff", "--name-only", mb, head, "--", ".", *BOOK).split() if mb else []:
        if any(match(f, g) for g in EXCL):
            continue
        have = {x.strip() for x in git("show", f"{sha}:{f}").splitlines()}
        a = h = 0
        for x in git("diff", "-U0", mb, head, "--", f).splitlines():
            if x.startswith("+") and not x.startswith("+++") and len(x.strip()) > 12:
                a, h = a + 1, h + (x[1:].strip() in have)
        added, held = added + a, held + h
        rows.append((f, h, a))
    if per_file:
        for f, h, a in rows:
            print(f"    {h}/{a} {f}")
    return held, added, mb[:12]


head = sys.argv[1]
for i, sha in enumerate(sys.argv[2:]):
    h, a, mb = holds(head, sha, per_file=(i == 0))
    print(
        f"head {head[:12]} at {sha[:12]}: held {h} of {a} (fork {mb}) -> {'holds' if 2 * h >= a else 'does NOT hold'}"
    )
