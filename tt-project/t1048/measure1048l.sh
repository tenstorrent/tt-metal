#!/bin/bash
# measure1048l.sh <shards>: measure every export of the low-resolution row (score1048l.py measure), Chili's
# clips first and alone (LOWRES-RULE.txt: Chili seed 43 is measured before any low-resolution clip is scored),
# then <shards> loops side by side, each call a few files on one scoring place (harness/bin/fasth3-score);
# after each call the sheets and the per-cell `ttp note "result: ..."` (score1048l.py sheets, notes).
# Run from tt-project, detached: ttp detach --step none <name> -- bash t1048/measure1048l.sh 2
cd "$(dirname "$0")/.." || exit 1
N=${1:-2}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
shard() { # shard <i> [env...]: calls until nothing is left for this shard
  local i=$1 rc
  while :; do
    env T1048_MAX=3 "${@:2}" harness/bin/fasth3-score --py t1048/score1048l.py measure "$i/$N"; rc=$?
    if [ -z "${*:2}" ]; then
      harness/bin/fasth3-cpu $PY -I t1048/score1048l.py sheets
      harness/bin/fasth3-cpu $PY -I t1048/score1048l.py notes
    fi
    [ $rc = 3 ] || return $rc
  done
}
pids=(); for i in $(seq 0 $((N - 1))); do shard "$i" T1048_ONLY=ref: & pids+=($!); done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
[ $bad = 0 ] || { echo "measure1048l: the reference clips did not all measure; no low-resolution clip is scored"; exit 1; }
echo "measure1048l: reference clips measured $(TZ=America/Los_Angeles date '+%H:%M PST')"
pids=(); for i in $(seq 0 $((N - 1))); do shard "$i" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || bad=1; done
echo "measure1048l: ended $(TZ=America/Los_Angeles date '+%H:%M PST') bad=$bad"
exit $bad
