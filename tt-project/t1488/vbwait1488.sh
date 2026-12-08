#!/bin/bash
# Task 1488: start the VBench list once a scoring route is up (read-only checks every 5 min, at most 12 h), through
# fasth3-score only (it picks the route; nothing is scored on blx04). Launch:
#   ttp detach vbwait1488 --idle-ok "waits on the scoring host" -- bash tt-project/t1488/vbwait1488.sh
B=/home/smarton/fasth3/tt-metal/tt-project/harness/bin
L=/home/smarton/fasth3/data/t1488/vb/list.txt
for i in $(seq 144); do
  if "$B/fasth3-score-bean" up > /dev/null 2>&1 || "$B/fasth3-exabox-conn" up > /dev/null 2>&1; then
    "$B/fasth3-score" --list "$L"; rc=$?
    echo "$(date '+%F %T %Z') fasth3-score --list ended rc=$rc"
    [ $rc = 75 ] || exit $rc
  fi
  sleep 300
done
echo "no scoring route in 12 h: nothing scored"; exit 75
