#!/bin/bash
# Task 1226: commit arm E's chain records in the project root once the waiter chain1226e2 has ended.
# The wake runs it as its first step (an on_pass_cmd must write the hand-off itself, and this task's wake has to
# look at stills): the records must not stay modified in the root.
# Commits only these paths, on the root's branch, through tp-commit. Always exits 0.
cd /home/smarton/fasth3/tt-metal || exit 0
paths=()
for f in tt-project/t1226/chain1226e.* tt-project/t1226/spec-chain1226e.txt; do
  [ -f "$f" ] && paths+=("$f")
done
[ "${#paths[@]}" -gt 0 ] || exit 0
tt-project/harness/bin/tp-commit "tt-project: t1226 arm E's chain records after its waiter ended

Co-Authored-By: Claude <noreply@anthropic.com>" "${paths[@]}" || true
exit 0
