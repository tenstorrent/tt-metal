#!/bin/bash
# task 1917, run 7644: a waiter of an earlier run (a sender or the sheet job) ends with code 75 when its wait runs out
# while the route to the yyz2 boxes is down. This job waits for that end and, on 75 only, starts the same command
# again with WAIT_S set to reach UNTIL (unix seconds): no model run is spent on a restart. Any other code of the
# first waiter is this job's code (9: it is gone with no code). It sends and copies nothing itself.
# again1917.sh <stem of the first waiter's .rc/.started files> <UNTIL> <command...>
# Run detached: ttp detach t1917-<name>2 --step none --idle-ok "waits on <name>" -- bash tt-project/t1917/again1917.sh <stem> <UNTIL> <command...>
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
X=${1:?stem}; U=${2:?until}; shift 2
while [ ! -e $X.rc ]; do
  sleep 60
  [ -d /proc/$(tr -dc 0-9 < $X.started) ] || { sleep 30; [ -e $X.rc ] || { echo "again1917: $X is gone with no exit code"; exit 9; }; }
done
c=$(tr -dc 0-9 < $X.rc)
[ "$c" = 75 ] || { echo "again1917: $X ended with $c"; exit "$c"; }
W=$(( U - $(date +%s) ))
[ $W -gt 600 ] || { echo "again1917: too late for a new wait"; exit 75; }
echo "again1917: $(TZ=America/Los_Angeles date '+%H:%M PST') $X ended with 75: started again ($*), to wait $W s"
WAIT_S=$W exec "$@"
