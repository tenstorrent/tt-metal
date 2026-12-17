#!/bin/bash
# Task 1971: start the next chain launch once the running one has ended, so only one job of mine is ever out and no
# model run sits between them. bash next1971.sh <rc file of the running chain> <chain args ...>
# Waits (at most 3 h) for the rc file, then runs chain1971-box.sh with the given jobs: a try with a broker record is
# adopted, a job with all cells done is passed over, a failed job stops the new launch at the same place (exit 6).
W=$1; shift
cd /home/smarton/fasth3/tt-metal || exit 2
n=0
while [ ! -s "$W" ]; do
  n=$((n + 1)); [ $n -le 540 ] || { echo "next1971: $W is not there after 3 h"; exit 75; }
  sleep 20
done
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') next1971: the earlier chain ended with rc $(cat "$W" | tr '\n' ' ')"
exec bash tt-project/t1971/chain1971-box.sh "$@"
