#!/bin/bash
# run-e-wait.sh [bound seconds]: the coordinator's update of 06:10 PST 12-03: task #1226 submits no new blx04 job while
# /home/smarton/fasth3/private/urgent-2779-rows-out is absent (the LCM order, message id 2779, goes first on blx04).
# Job 429 (arm E, queued 05:52 PST before that update, never started) was cancelled by this task at 06:13 PST and its
# launcher stopped. This waits for the file, then runs run-e.sh: chain1226.sh adopts job 429 as cancelled in the queue
# (no try) and submits arm E's job. Run detached only:
#   ttp detach chain1226e2 --idle-ok "waits on the urgent-2779 file, then on the blx04 broker" -- bash tt-project/t1226/run-e-wait.sh
set -u
F=/home/smarton/fasth3/private/urgent-2779-rows-out
bound=$(( $(date +%s) + ${1:-28800} ))
while [ ! -e "$F" ]; do
  [ "$(date +%s)" -ge "$bound" ] && { echo "run-e-wait: time bound reached, $F is still absent: (e) not submitted"; exit 8; }
  sleep 60
done
echo "run-e-wait: $F exists at $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): run-e.sh starts"
exec bash /home/smarton/fasth3/tt-metal/tt-project/t1226/run-e.sh 14400
