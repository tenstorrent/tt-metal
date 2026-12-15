#!/bin/bash
# task 1917, run 7644: sender r5c (sendr5.sh c, run 7596: fl243's device job r6a) ends with code 75 at 07:36 PST 12-15
# if fl243's fp32 forward-1 file has not arrived by then (the route to yyz2-d35u02 is down). This job waits for its end
# and, on 75 only, starts the same sender again with a wait until 13:20 PST: no model run is spent on a restart.
# It ends with the sender's code (0: the fl243 row is posted). It sends nothing itself.
# Run detached: ttp detach t1917-r5c2 --step none --idle-ok "waits on the fl243 sender" -- bash tt-project/t1917/r5c2.sh
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
X=tt-project/state/runs/7596/t1917-r5c
while [ ! -e $X.rc ]; do
  sleep 60
  [ -d /proc/$(tr -dc 0-9 < $X.started) ] || { sleep 30; [ -e $X.rc ] || { echo "r5c2: sender r5c is gone with no exit code"; exit 9; }; }
done
c=$(tr -dc 0-9 < $X.rc)
[ "$c" = 75 ] || { echo "r5c2: sender r5c ended with $c"; exit "$c"; }
W=$(( 1797369600 - $(date +%s) ))
[ $W -gt 600 ] || { echo "r5c2: too late for a new wait"; exit 75; }
echo "r5c2: $(TZ=America/Los_Angeles date '+%H:%M PST') sender r5c ended with 75: started again, to wait until 13:20 PST"
WAIT_S=$W exec bash tt-project/t1917/sendr5.sh c
