#!/usr/bin/env python3
"""Second pass over the code-off refs: replay each ref's code commits, oldest first, on a scratch
index that starts at origin/ltx-rt (git apply --3way --cached), and record per commit whether it
changes the tree (lines added that ltx-rt lacks), is already there, or conflicts."""
import json
import os
import sys
import tempfile

from reflib import TIP, code_files, git_proc

# A ref with more commits off the tip than this is a long lineage, not one change: it is not replayed.
MAX_COMMITS = 60


def added(numstat):
    return sum(int(x.split("\t")[0]) for x in numstat if x.split("\t")[0].isdigit())


def replay_ref(ref, tip_tree, env):
    """Per code commit of `ref`: its state on the scratch index.  Returns the rows and the tree reached."""
    git_proc("read-tree", TIP, env=env)
    cur = tip_tree
    out = []
    for c in git_proc("cherry", TIP, ref).stdout.split("\n"):
        if not c:
            continue
        sign, h = c.split()
        files = code_files(h)
        if not files:
            continue
        subj = git_proc("log", "-1", "--format=%s", h).stdout.strip()[:100]
        if sign == "-":
            out.append({"h": h[:12], "s": subj, "state": "same-patch-id", "new": 0})
            continue
        diff = git_proc("show", "--no-renames", "--format=", "--binary", h, "--", *files).stdout
        p = git_proc("apply", "--3way", "--cached", "-", inp=diff, env=env)
        unmerged = git_proc("ls-files", "-u", env=env).stdout.strip()
        if p.returncode or unmerged:
            out.append({"h": h[:12], "s": subj, "state": "conflict", "new": None, "files": files[:6]})
            git_proc("read-tree", cur, env=env)
            continue
        new = git_proc("write-tree", env=env).stdout.strip()
        if new == cur:
            out.append({"h": h[:12], "s": subj, "state": "present", "new": 0})
            continue
        ns = git_proc("diff", "--numstat", cur, new).stdout.splitlines()
        out.append(
            {"h": h[:12], "s": subj, "state": "absent", "new": added(ns), "files": [x.split("\t")[2] for x in ns][:8]}
        )
        cur = new
    return out, cur


def main():
    tip_tree = git_proc("rev-parse", TIP + "^{tree}").stdout.strip()
    seen = {}
    for line in open(sys.argv[1]):
        r = json.loads(line)
        if r["cls"] != "code-off" or r["n_unique"] > MAX_COMMITS:
            continue
        if r["sha"] in seen:
            print(json.dumps({"ref": r["ref"], "sha": r["sha"], "same_as": seen[r["sha"]]}), flush=True)
            continue
        seen[r["sha"]] = r["ref"]
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, GIT_INDEX_FILE=os.path.join(d, "idx"))
            out, cur = replay_ref(r["ref"], tip_tree, env)
        tot = git_proc("diff", "--numstat", tip_tree, cur).stdout.splitlines()
        row = {"ref": r["ref"], "sha": r["sha"], "task": r["task"], "date": r["date"], "commits": out}
        row["net_added"] = added(tot)
        row["net_files"] = [x.split("\t")[2] for x in tot]
        print(json.dumps(row), flush=True)


main()
