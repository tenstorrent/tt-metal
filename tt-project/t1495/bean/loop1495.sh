#!/bin/bash
# Task 1495, on blx04: keeps one arm's chain going without a model run. It runs `RESUME=1 go1495.sh <ARM>` again after
# each exit 2 (the render left its box on a stop; the saved forwards are on blx04) and ends on any other code.
#   loop1495.sh W|N        (start it with ttp detach; FIND_S, WAITW_S, TAKE_S, LEAVE_S and GUARD_S go on to go1495.sh)
# Ends with go1495.sh's own code (0 clip fetched | 1 | 3 | 5 | 6 | 7), or with 8 after STALL (default 4) leaves in a
# row that saved no new forward, or after LOOPS (default 40) launches: then a person or a model run looks.
# Between two launches <ARM>/chain.pid names this loop and <ARM>/EXIT is removed, so wake1495.sh does not read the gap
# as a dead chain; <ARM>/EXIT is left only when the loop ends.
ARM=${1:-}
case "$ARM" in W | N) ;; *) echo "usage: loop1495.sh W|N"; exit 3 ;; esac
E=/home/smarton/fasth3/tt-metal/tt-project/t1495; D=/home/smarton/fasth3/data/t1495/$ARM
STALL=${STALL:-4}; LOOPS=${LOOPS:-40}
mkdir -p "$D"
pst() { TZ=America/Los_Angeles date +'%m-%d %H:%M PST'; }
say() { echo "$(pst) loop: $*" >> "$D/go.log"; echo "$(pst) loop: $*"; }
fwds() { ls "$D"/state/p[12]-fwd-*.npy 2> /dev/null | wc -l; }
cp=
trap '[ -z "$cp" ] || kill -TERM "$cp" 2> /dev/null; exit 143' TERM INT
n=0; stall=0
while :; do
  n=$((n + 1)); f0=$(fwds)
  RESUME=1 bash "$E/bean/go1495.sh" "$ARM" &
  cp=$!; wait "$cp"; rc=$?; cp=
  [ $rc = 2 ] || { say "launch $n ended with rc $rc: the loop ends"; exit $rc; }
  echo $$ > "$D/chain.pid"; rm -f "$D/EXIT"
  f1=$(fwds)
  if [ "$f1" -gt "$f0" ]; then stall=0; else stall=$((stall + 1)); fi
  say "launch $n left its box (rc 2): $f1 saved forwards on blx04 ($f0 before); $stall leaves in a row without a new one"
  if [ $stall -ge "$STALL" ] || [ $n -ge "$LOOPS" ]; then
    say "$stall leaves in a row without a new forward ($n launches): the loop stops (rc 8)"
    echo "8 $(pst)" > "$D/EXIT"; exit 8
  fi
  sleep 60
done
