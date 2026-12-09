#!/bin/bash
# Task 1667, f201: Flash device jobs go first. Waits (a read every 2 min, nothing asked of the box) until task 1668's
# Flash sweep (run 6386, detached job sweep1668f) has ended, then runs the timing chain chain1667f.sh, whose own gate
# and lock still decide each job. Ends CHAIN1667F HELD (exit 75) when the sweep still runs after T1667_AFTER_MAX s.
P=/home/smarton/fasth3/tt-metal/tt-project
RC=${T1667_AFTER:-$P/state/runs/6386/sweep1668f.rc}
now() { TZ=America/Toronto date '+%H:%M:%S EST'; }
t0=$(date +%s)
while [ -e "${RC%.rc}.started" ] && [ ! -e "$RC" ]; do
  if [ $(($(date +%s) - t0)) -ge "${T1667_AFTER_MAX:-9000}" ]; then
    echo "$(now) CHAIN1667F HELD: task 1668's Flash sweep still runs on f201 after $((($(date +%s) - t0) / 60)) min, nothing sent"
    exit 75
  fi
  sleep 120
done
echo "$(now) task 1668's Flash sweep is over (rc $(cat "$RC" 2> /dev/null || echo unread)): the timing chain starts"
exec bash $P/t1667/chain1667f.sh
