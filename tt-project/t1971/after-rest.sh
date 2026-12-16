#!/bin/bash
# after-rest.sh <chain .rc file> [job ...]: runs after-job.sh for each job (default j3 j4 j5) once its
# chain step has ended: a line in chain-steps.log with an exit other than 7 (7 = the job goes on in
# its next try), or the chain itself has ended. Model-free; started with ttp detach.
set -u
cd /home/smarton/fasth3/tt-metal
Q=/home/smarton/fasth3/data/t1971
RC=$1; shift
[ $# -gt 0 ] || set -- j3 j4 j5
for j in "$@"; do
  while :; do
    grep -E " $j try [0-9]+: job [^ ]+ exit " $Q/chain-steps.log 2>/dev/null | grep -qv ' exit 7$' && break
    [ -e "$RC" ] && break
    sleep 60
  done
  if [ -s $Q/out/$j/clips.jsonl ]; then
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') after-job $j starts"
    bash tt-project/t1971/after-job.sh $j; echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') after-job $j rc=$?"
  else
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $j: no clips.jsonl, nothing read"
  fi
done
