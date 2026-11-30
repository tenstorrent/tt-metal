#!/bin/bash
# t1029 wake probe (read only): exit 0 when a step this task waits on has ended or the logs went silent
# for 90 minutes, else 1. One argument: what was judged already (none | tf2).
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs
D=/home/smarton/fasth3/data/t1029
seen=${1:-none}
echo "t1029 waits for the forward-2 check (tf2/tf2.json, job tf2now of run 3824) and then forward 3 (tf23.ready, driver go1029n of run 3794); judged so far: $seen"
[ -e $D/tf23.ready ] && { echo "tf23.ready is there"; exit 0; }
[ "$seen" = none ] && [ -s $D/tf2/tf2.json ] && { echo "tf2.json is there"; exit 0; }
[ -e $R/3794/go1029n.rc ] && { echo "the driver ended: rc $(cat $R/3794/go1029n.rc)"; exit 0; }
[ -d /proc/397477 ] || { echo "the driver's process is gone"; exit 0; }
if [ -e $R/3824/tf2now.rc ] && [ "$(cat $R/3824/tf2now.rc)" != 0 ]; then echo "tf2now failed: rc $(cat $R/3824/tf2now.rc)"; exit 0; fi
new=$(stat -c %Y $R/3794/go1029n.log $R/3824/tf2now.log $R/3824/hb1029.log 2>/dev/null | sort -n | tail -1)
[ $(( $(date +%s) - ${new:-0} )) -gt 5400 ] && { echo "no log line for 90 minutes"; exit 0; }
exit 1
