#!/bin/bash
# t1039: floor numbers as the clips land, so the table does not wait for the job's end (order 1837: the first
# result note the minute the 8-forward pairs are scored). Runs post1039.py numbers for the label every 15 s until
# the chain ends that label; fasth3-cpu's per-task lock keeps it and the chain's own post step one at a time, and a
# clip already in floor.jsonl is skipped.   early1039.sh <sha12> <label>
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
SHA=${1:?sha12}; LABEL=${2:?label}; O=/home/smarton/fasth3/data/t1039/out/$SHA-$LABEL
while ! bash $D/wait1039.sh $LABEL > /dev/null 2>&1; do
  if ls $O/${LABEL}_f*_s[0-9][0-9].mp4 > /dev/null 2>&1; then
    $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $D/post1039.py numbers $SHA $LABEL | cut -c1-300
  fi
  sleep 15
done
echo "EARLY done $LABEL $(TZ=America/Los_Angeles date '+%H:%M PST')"
