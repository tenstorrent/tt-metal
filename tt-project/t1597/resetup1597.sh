#!/bin/bash
# t1597, blx04 side: runs the set-up (stage1597.sh all) again until its markers are whole. The ssh route to f201 (a
# loopback forward on blx04, port 2223) dropped at 01:37 EST 12-09 in the middle of the first run. This waits the
# route out, a try a minute, waits for a box1597.sh process a lost ssh may have left on the box, then runs the set-up
# again: each of its steps skips what its marker says is done. It opens no device and takes no lock.
# Usage: ttp detach resetup1597 --idle-ok "waits on the route to f201, copies and downloads" -- tt-project/t1597/resetup1597.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; T=/home/smarton/fasth3-f201
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
W0=$(date +%s); try=0; last=
while :; do
  # read only: when the box came up, and whether a weights run of ours still holds its lock there (stage1597.sh
  # starts the weights step under `flock -n $T/tmp/weights.lock`)
  out=$($SSH $BOX "uptime -s; mkdir -p $T/tmp; flock -n $T/tmp/weights.lock true && echo 0 || echo 1" 2> /dev/null); rc=$?
  now=$(date +%s)
  if [ $rc != 0 ]; then
    [ "$last" = down ] || say "no route to f201 (ssh rc=$rc): waiting, a try a minute"
    last=down
    [ $((now - W0)) -ge 14400 ] && { say "RESETUP_STOP no route to f201 for 4 h"; exit 75; }
    sleep 60; continue
  fi
  W0=$now; up=$(echo "$out" | head -n 1); n=$(echo "$out" | tail -n 1)
  if [ "${n:-0}" != 0 ]; then
    [ "$last" = busy ] || say "route up (box up since $up, its clock); a weights run of the earlier try still holds its lock there: waiting for it"
    last=busy; sleep 60; continue
  fi
  try=$((try + 1)); last=run
  say "try $try: route up (box up since $up, its clock): running the set-up"
  $P/t1597/stage1597.sh all; rc=$?
  [ $rc = 0 ] && { say "RESETUP_DONE on try $try"; exit 0; }
  say "try $try: set-up rc=$rc"
  [ $try -ge 8 ] && { say "RESETUP_FAIL after 8 tries"; exit 1; }
  sleep 60
done
