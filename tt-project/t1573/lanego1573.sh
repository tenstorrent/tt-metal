#!/bin/bash
# t1573: the step after the blx04 chain, without a model run: when chain1573 ended itself for a READY lane (rc 75 and
# chain1573.lane) and yyz2-c21u08 is READY (the lane the coordinator named for this task), run the arms there.
# Usage (detached): lanego1573.sh <the chain's rc file>
# Exit: 0 the lane arms ran and the table is written, or the chain ended with all arms done; 4 the wake decides
# (another lane is READY, or the marker names another task's job first); else lane1573.sh's code.
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1573; RC=${1:?rc file}; A=yyz2-c21u08
say() { echo "[lanego] $(date -u '+%F %T') $*"; }
while [ ! -s "$RC" ]; do sleep 60; done
rc=$(tr -dc 0-9 < "$RC"); say "chain1573 ended, rc $rc"
[ "$rc" = 75 ] && [ -s $D/chain1573.lane ] || { say "no move to a lane (rc $rc): the wake reads the chain's result"; exit 0; }
read -r _ _ F < <(awk -v a="$A" '$1 == a' $P/harness/bin/fasth3-lanes.txt)
txt=$(timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=10 $A "cat $F/READY" < /dev/null 2> /dev/null) || { say "READY lane is $(cat $D/chain1573.lane), not $A: the wake decides"; exit 4; }
other=$(echo "$txt" | grep -i 'first job' | grep -oE 'task #?[0-9]+' | grep -v 1573 | head -n 1)
[ -z "$other" ] || { say "$A's marker gives the first job to $other: the wake decides"; exit 4; }
exec bash $D/lane1573.sh $A "1a 1c 1d"
