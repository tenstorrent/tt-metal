#!/usr/bin/env python3
"""Second pass over the code-off refs: replay each ref's code commits, oldest first, on a scratch
index that starts at origin/ltx-rt (git apply --3way --cached), and record per commit whether it
changes the tree (lines added that ltx-rt lacks), is already there, or conflicts."""
import json, os, re, subprocess, sys, tempfile

TIP = "origin/ltx-rt"
NOTES = re.compile(r"^(tmp/|tt-project/|scratch/|READY_[^/]*[.]md$)|(^|/)NOTES[.]md$")


def git(*a, inp=None, env=None):
    return subprocess.run(["git", *a], input=inp, capture_output=True, text=True, env=env)


tip_tree = git("rev-parse", TIP + "^{tree}").stdout.strip()
seen = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["cls"] != "code-off" or r["n_unique"] > 60:
        continue
    if r["sha"] in seen:
        print(json.dumps({"ref": r["ref"], "sha": r["sha"], "same_as": seen[r["sha"]]}), flush=True)
        continue
    seen[r["sha"]] = r["ref"]
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, GIT_INDEX_FILE=os.path.join(d, "idx"))
        git("read-tree", TIP, env=env)
        cur = tip_tree
        out = []
        for c in git("cherry", TIP, r["ref"]).stdout.split("\n"):
            if not c:
                continue
            sign, h = c.split()
            files = [
                f
                for f in git("show", "--no-renames", "--format=", "--name-only", h).stdout.split("\n")
                if f and not NOTES.search(f)
            ]
            if not files:
                continue
            subj = git("log", "-1", "--format=%s", h).stdout.strip()[:100]
            if sign == "-":
                out.append({"h": h[:12], "s": subj, "state": "same-patch-id", "new": 0})
                continue
            diff = git("show", "--no-renames", "--format=", "--binary", h, "--", *files).stdout
            p = git("apply", "--3way", "--cached", "-", inp=diff, env=env)
            unmerged = git("ls-files", "-u", env=env).stdout.strip()
            if p.returncode or unmerged:
                out.append({"h": h[:12], "s": subj, "state": "conflict", "new": None, "files": files[:6]})
                git("read-tree", cur, env=env)
                continue
            new = git("write-tree", env=env).stdout.strip()
            if new == cur:
                out.append({"h": h[:12], "s": subj, "state": "present", "new": 0})
            else:
                ns = git("diff", "--numstat", cur, new).stdout.splitlines()
                add = sum(int(x.split("\t")[0]) for x in ns if x.split("\t")[0].isdigit())
                out.append(
                    {"h": h[:12], "s": subj, "state": "absent", "new": add, "files": [x.split("\t")[2] for x in ns][:8]}
                )
                cur = new
        tot = git("diff", "--numstat", tip_tree, cur).stdout.splitlines()
        print(
            json.dumps(
                {
                    "ref": r["ref"],
                    "sha": r["sha"],
                    "task": r["task"],
                    "date": r["date"],
                    "commits": out,
                    "net_added": sum(int(x.split("\t")[0]) for x in tot if x.split("\t")[0].isdigit()),
                    "net_files": [x.split("\t")[2] for x in tot],
                }
            ),
            flush=True,
        )
