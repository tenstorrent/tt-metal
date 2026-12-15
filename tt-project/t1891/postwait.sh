#!/bin/bash
# t1891 (run 7552): waits for the land driver t1891-land3 of run 7542, then runs post1891.sh (the after-landing
# notes and p1r2's box hours). Runs detached; sends no device job and pushes nothing.
# Lines start with POSTWAIT. Exit: post1891.sh's code (0 told; 3 the land driver did not land; 4 it left no rc;
# 5 a note was not sent); 6: the land driver did not end in the wait.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
LAND=${T1891_POST_LAND:-$ROOT/tt-project/state/runs/7542/t1891-land3}
WAIT_S=${T1891_POSTWAIT_S:-12900}   # the land driver's own waits: 7200 s for the chain + 5400 s for the push
t0=$(date +%s)
while :; do
  "$TTP" detach --check "$LAND.rc" >/dev/null 2>&1; c=$?
  [ $c = 1 ] || break
  [ $(( $(date +%s) - t0 )) -lt "$WAIT_S" ] || { echo "POSTWAIT stop: the land driver did not end in $WAIT_S s"; exit 6; }
  sleep 20
done
echo "POSTWAIT the land driver ended (check rc $c) at $(TZ=America/Los_Angeles date '+%H:%M PST')"
bash "$ROOT/tt-project/worktrees/t1891/tt-project/t1891/post1891.sh"
