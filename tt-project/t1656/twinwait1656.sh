#!/bin/bash
# Task 1656: start the twin stage on the other lane once the cheap checks' base clip of seed 44 is on blx04.
#   twinwait1656.sh <rc file of the c chain> <lane of the twin>
# Waits (a check every 30 s, at most 60 min) for out/fl1656c-base/fl1656c-base-ex4s-n243-f6-e-s44.json, then runs
# `BOX1656=<lane> chain1656.sh t`. Ends with 3 when the c chain ended without that clip, 4 on the time limit.
set -u
H=$(cd "$(dirname "$0")" && pwd)
RC=${1:?rc file of the c chain}; LANE=${2:?lane of the twin}
REC=${T1656_ROOT:-/home/smarton/fasth3/data/t1656}/out/fl1656c-base/fl1656c-base-ex4s-n243-f6-e-s44.json
END=$(($(date +%s) + 3600))
until [ -s "$REC" ]; do
  [ -e "$RC" ] && { sleep 5; [ -s "$REC" ] && break; echo "twinwait1656: the c chain ended with no base clip of seed 44: no twin"; exit 3; }
  [ "$(date +%s)" -lt $END ] || { echo "twinwait1656: no base clip of seed 44 after 60 min"; exit 4; }
  sleep 30
done
echo "twinwait1656: $(date '+%H:%M:%S %Z') the base clip is here: stage t on $LANE"
BOX1656=$LANE exec "$H/chain1656.sh" t
