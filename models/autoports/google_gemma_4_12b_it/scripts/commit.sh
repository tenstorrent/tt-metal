#!/bin/bash
# commit.sh "message" paths...  (paths relative to the caller's cwd or absolute; pre-commit may rewrite files and
# abort the first try: retry, never amend)
M=$1; shift
P=(); for p in "$@"; do P+=("$(realpath -m "$p")"); done
cd /home/ttuser/bringup-gemma4-12b-p150/tt-metal
for i in 1 2 3; do
  while [ -e .git/index.lock ]; do sleep 2; done
  git add "${P[@]}" && git commit -q -m "$M" -- "${P[@]}" >/tmp/claude-1000/commit_out_$$.txt 2>&1 && break
done
git log --oneline -1
