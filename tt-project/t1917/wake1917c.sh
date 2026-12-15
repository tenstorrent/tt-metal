#!/bin/bash
# task 1917: wake probe after run 7630 (the route to the yyz2 boxes went down about 00:45 PST 12-15).
# wake1917c.sh <soft cap> <hard cap>, unix seconds. Exit 0 = wake (the line says why), 1 = not yet.
# It adds to wake1917b.sh (called with no cap): the sender of the feed check (job r5d, run 7630), the end of every
# watcher (the full table), and a soft cap that wakes only once the route has answered for 40 minutes (a run can do
# nothing while it is down; beat1917.sh posts the progress notes meanwhile). The hard cap wakes whatever the route does.
# Writes only the probe counters in wake-state-b (as wake1917b.sh does) and route.up there.
# An event the next run has handled is switched off with: touch /home/smarton/fasth3/private/t1917/wake-state-b/seen-<event>
set -u
cd /home/smarton/fasth3/tt-metal || exit 0
SOFT=${1:-0}; HARD=${2:-0}; P=/home/smarton/fasth3/private/t1917; ST=$P/wake-state-b; R=tt-project/state/runs; N=$(date +%s)
mkdir -p $ST
ev() { [ ! -e $ST/seen-$1 ]; }
[ "$HARD" -gt 0 ] && [ $N -ge "$HARD" ] && { echo "task 1917: the hard time cap of the wait is reached"; exit 0; }
x=$R/7630/t1917-r5d
if [ -e $x.rc ]; then
  c=$(tr -dc 0-9 < $x.rc)
  [ "$c" != 0 ] && ev rc-r5d && { echo "task 1917: the sender of the feed check (job r5d) ended with $c (4 driver not staged, 6 the device job failed, 7 no check in its rows, 75 the wait ran out): its log $x.log"; exit 0; }
elif [ -s $x.started ] && [ ! -d /proc/$(tr -dc 0-9 < $x.started) ]; then
  ev dead-r5d && { echo "task 1917: the sender of the feed check is gone with no exit code"; exit 0; }
fi
grep -q "THE FEED DID NOT TAKE" $P/note-r5d.txt 2> /dev/null && ev feed-not && { echo "task 1917: the feed check of R5 says the feed did not take: the row of job r5b must be rerun or explained"; exit 0; }
[ -e $R/7574/t1917-fw2-twin.rc ] && [ -e $R/7596/t1917-r5c.rc ] && [ -e $x.rc ] && [ -e $R/7574/t1917-fw2-r3.rc ] && [ -e $R/7596/t1917-sheetw.rc ] \
  && ev all && { echo "task 1917: every watcher and sender has ended: the full table is due"; exit 0; }
o=$(bash tt-project/t1917/wake1917b.sh 0); c=$?
[ $c = 0 ] && { echo "$o"; exit 0; }
if timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=20 yyz2-d30u08 true 2> /dev/null; then
  [ -s $ST/route.up ] || echo $N > $ST/route.up
  if [ "$SOFT" -gt 0 ] && [ $N -ge "$SOFT" ] && [ $(( N - $(tr -dc 0-9 < $ST/route.up) )) -ge 2400 ] && ev soft; then
    echo "task 1917: the soft time cap is reached and the route has answered for 40 minutes"; exit 0
  fi
else
  rm -f $ST/route.up
fi
echo "task 1917: waiting on its row watchers, the feed check and the CPU runs; the route to the yyz2 boxes sets the times"
exit 1
