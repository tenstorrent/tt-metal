#!/bin/bash
# task 1917: ends the CPU run on yyz2-d35u02 at once (the serving project's word) and holds a start not yet made.
# r5stop1917.sh ["why"]   (only the pids the chain recorded; undo of the hold: rm /home/smarton/fasth3/private/t1917/r5-hold)
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02/cpu1917; P=/home/smarton/fasth3/private/t1917
touch $P/r5-hold
O=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "bash $T/bin/r5chain1917.sh --stop $T" < /dev/null 2>&1 | tr '\n' ';' | cut -c1-200)
WHY=${1:-}; [ -z "$WHY" ] && WHY="the serving project's word"; [ -z "$O" ] && O="the box did not answer; a start not yet made is held"
N="ROWS per-forward read, times: task 1917's CPU run on yyz2-d35u02 was ended at $(TZ=America/Los_Angeles date '+%H:%M PST') ($WHY): $O. R5 follows R3's cores (about 02:55 PST 12-15), fl243 after it."
echo "$N"; ttp note "${N:0:870}"
