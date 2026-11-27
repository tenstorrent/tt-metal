#!/bin/bash
# retry_when of task #800: exit 0 once both test runs are over (or the second was never submitted), 1 while
# one is queued or running. Read-only.
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t800; r2=$(cat $T/run2.run 2>/dev/null)
if [ -z "$r2" ]; then
  [ -e tt-project/state/runs/3034/t800-run2.rc ] || { echo "[t800] run 2 is not submitted yet (run2.sh still waits on the login node)"; exit 1; }
  r2="FAILED: run2.sh ended without a run ($(tr '\n' ' ' < tt-project/state/runs/3034/t800-run2.rc))"
fi
runs=t800-batch-1127T112650; case $r2 in FAILED*) echo "[t800] run 2: $r2";; *) runs="$runs $r2";; esac
for r in $runs; do
  o=$(timeout 50 tt-project/exabox/submit.sh status $r 2>&1); rc=$?; echo "$o" | tail -1
  [ $rc = 0 ] || exit 1
done
echo "[t800] the test runs are over"; exit 0
