#!/bin/bash
# t1048 exact-math split (SPLIT-RULE.txt): several labels of run1048.sh in one blx04 broker job, one after another,
# each with its own model load (every exactness switch is read when the model is built).
#   runsplit1048.sh <commit> <label,label,...> [check]
# A label whose out folder holds `done` is skipped, so the next job resumes where this one ran out of time.
# Exit 0: every label done; 7: out of time or preempted (a rerun resumes); else the failing label's exit code.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1048
SHA=${1:?commit}; LABELS=${2:?labels}; T0=$(date +%s); BUDGET=570; STOP=
trap 'STOP=1' TERM INT
for L in ${LABELS//,/ }; do
  if [ "$3" = check ]; then bash $D/run1048.sh "$SHA" "$L" check || exit $?; continue; fi
  if [ -e $R/out/${SHA:0:12}-$L/done ]; then echo "[t1048] $L: done already"; continue; fi
  left=$((BUDGET - $(date +%s) + T0))
  if [ -n "$STOP" ] || [ $left -lt 150 ]; then echo "[t1048] stops before $L ($left s left): a rerun resumes"; echo "T1048_EXIT=7"; exit 7; fi
  bash $D/run1048.sh "$SHA" "$L" $left; rc=$?
  [ $rc = 0 ] || exit $rc
done
[ "$3" = check ] || echo "T1048_EXIT=0"
exit 0
