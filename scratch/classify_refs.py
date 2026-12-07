#!/usr/bin/env python3
"""Classify each recent ttp/t* branch and archive/* tag against origin/ltx-rt (git facts only).

Per ref: commits not on origin/ltx-rt, how many touch code, and per code commit whether its patch is
on ltx-rt (same patch id, or its diff reverse-applies to the tip) or applies forward or neither.
Run in a clean worktree whose HEAD is origin/ltx-rt.  Prints JSON lines.
"""
import json
import re
import sys

from reflib import TIP, code_files, git_proc


def code_added(commit, files):
    n = 0
    numstat = git_proc("show", "--no-renames", "--format=", "--numstat", commit, "--", *files, check=True).stdout
    for line in numstat.splitlines():
        a = line.split("\t")[0]
        n += int(a) if a.isdigit() else 0
    return n


def patch_state(commit, files):
    diff = git_proc("show", "--no-renames", "--format=", "--binary", commit, "--", *files, check=True).stdout
    if git_proc("apply", "--check", "-R", "-", inp=diff).returncode == 0:
        return "present"
    if git_proc("apply", "--check", "-", inp=diff).returncode == 0:
        return "absent-clean"
    if git_proc("apply", "--check", "--3way", "-", inp=diff).returncode == 0:
        return "absent-3way"
    return "conflict"


def main():
    for line in open(sys.argv[1]):
        ref, sha, _, date = line.split()
        m = re.match(r"(?:ttp|archive)/t(\d+)", ref)
        row = {"ref": ref, "sha": sha, "date": date, "task": int(m.group(1)) if m else None}
        if git_proc("merge-base", "--is-ancestor", ref, TIP).returncode == 0:
            row["cls"] = "on-ltx-rt"
            print(json.dumps(row), flush=True)
            continue
        cherry = git_proc("cherry", TIP, ref, check=True).stdout.split("\n")
        commits = []
        for c in cherry:
            if not c:
                continue
            sign, h = c.split()
            files = code_files(h)
            if not files:
                continue
            state = "same-patch-id" if sign == "-" else patch_state(h, files)
            commits.append(
                {
                    "h": h[:12],
                    "s": git_proc("log", "-1", "--format=%s", h, check=True).stdout.strip()[:110],
                    "state": state,
                    "added": code_added(h, files),
                    "ltx": any(f.startswith("models/tt_dit/") and "/ltx" in f for f in files),
                }
            )
        row["n_unique"] = len([c for c in cherry if c])
        row["code"] = commits
        row["code_added_off"] = sum(c["added"] for c in commits if c["state"] not in ("same-patch-id", "present"))
        if not commits:
            row["cls"] = "notes-only"
        elif all(c["state"] in ("same-patch-id", "present") for c in commits):
            row["cls"] = "code-on-ltx-rt"
        else:
            row["cls"] = "code-off"
        print(json.dumps(row), flush=True)


main()
