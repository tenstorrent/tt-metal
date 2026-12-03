#!/bin/bash
# refwait1200.sh: task #1200's CPU reference, started the moment chain A has passed the like-main job's gates
# (the spec: "start its sizing right after step 2 is submitted"), or once chain A has ended. Model-free wait, then
# refrun1200.sh with WAIT_MEM=1 (its own gates: 216 GB available, no other reference process). Kills nothing.
# usage (detached, resumable): ttp detach ref1200 --resumable --step none -- bash tt-project/t1200/refwait1200.sh
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1200
n=0
until grep -qE '^lm(: gates passed|: kept|\.[0-9]+ job=)' $D/s3hfc.results 2>/dev/null || [ -e $D/s3hfc.done ]; do
  n=$((n + 1)); [ $n -le 960 ] || { echo "refwait1200: the like-main job was not submitted in 8 h: reference not started"; exit 75; }
  sleep 30
done
echo "refwait1200: like-main submitted or chain ended $(TZ=America/Los_Angeles date '+%H:%M PST'): starting the reference's own gates"
WAIT_MEM=1 exec bash $D/refrun1200.sh "$@"
