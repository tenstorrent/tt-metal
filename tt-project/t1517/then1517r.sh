#!/bin/bash
# then1517r.sh <rc file of the detached chain dump1517r>: waits for the blx04 chain of job 3 to end (its rc file), then
# runs the rows of post1517r.sh on blx04's CPUs through fasth3-cpu. Started detached; it holds no device.
RC=$1; P=/home/smarton/fasth3/tt-metal/tt-project; end=$(( $(date +%s) + ${T1517_THEN_WAIT:-7200} ))
while [ ! -s "$RC" ]; do [ "$(date +%s)" -lt $end ] || { echo "then1517r: no rc file after the wait: $RC"; exit 75; }; sleep 20; done
echo "$(TZ=America/Toronto date '+%H:%M %Z') then1517r: the chain ended with rc $(cat $RC)"
[ "$(cat $RC)" = 0 ] || { echo "then1517r: the chain did not end with 0: no rows"; tail -20 ${RC%.rc}.log; exit 6; }
exec bash $P/t1517/post1517r.sh
