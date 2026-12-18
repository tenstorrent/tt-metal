#!/bin/bash
# commit.sh "<msg>" <paths...>: add+commit, waiting for other agents' git index locks and re-running after hook fixes.
msg="$1"; shift
cd "$(git rev-parse --show-toplevel)"
for i in $(seq 1 30); do
  while [ -e .git/index.lock ]; do sleep 1; done
  git add "$@" >/dev/null 2>&1 && git commit -qm "$msg" >/dev/null 2>&1 && { git log --oneline -1; exit 0; }
  git diff --cached --quiet -- "$@" && git diff --quiet -- "$@" && { echo "nothing to commit"; exit 0; }
  sleep 1
done
echo "commit failed"; exit 1
