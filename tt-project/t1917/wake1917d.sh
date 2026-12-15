#!/bin/bash
# task 1917: wake probe after run 7644. wake1917d.sh <soft cap> <hard cap>, unix seconds (soft 0 = none).
# Exit 0 = wake (the line says why), 1 = not yet. It adds to wake1917c.sh (which it ends in):
#   the patient row watchers of run 7644 (t1917-fw3-r3, -twin: watchfw1917b.sh) in place of those of run 7574,
#   the row of R3's forward 4 (three ways posted; or half against fp32 posted 45 minutes ago and the rest still out),
#   the restart job of the fl243 sender (t1917-r5c2) in place of sender r5c's code 75.
# The events of the old watchers (rc-r3, dead-r3, rc-twin, dead-twin, table, all, stale-r3, rc-r5c, mir-r3) were
# switched off in run 7644. Read-only but for the probe counters of wake1917b.sh / wake1917c.sh.
# An event the next run has handled is switched off with: touch /home/smarton/fasth3/private/t1917/wake-state-b/seen-<event>
set -u
cd /home/smarton/fasth3/tt-metal || exit 0
SOFT=${1:-0}; HARD=${2:-0}; P=/home/smarton/fasth3/private/t1917; ST=$P/wake-state-b; R=tt-project/state/runs; N=$(date +%s)
ev() { [ ! -e $ST/seen-$1 ]; }
[ "$HARD" -gt 0 ] && [ $N -ge "$HARD" ] && { echo "task 1917: the hard time cap of the wait is reached"; exit 0; }
for s in fw3-r3 fw3-twin r5c2; do
  x=$R/7644/t1917-$s
  if [ -e $x.rc ]; then
    c=$(tr -dc 0-9 < $x.rc)
    [ "$c" != 0 ] && ev rc-$s && { echo "task 1917: job $s of run 7644 ended with $c (75 the wait ran out; fw3: its log; r5c2: the fl243 sender's code, 6 the device job failed, 7 no row): $x.log"; exit 0; }
  elif [ -s $x.started ] && [ ! -d /proc/$(tr -dc 0-9 < $x.started) ]; then
    ev dead-$s && { echo "task 1917: job $s of run 7644 is gone with no exit code"; exit 0; }
  fi
done
if [ -s $P/note-fw-r3-forward4.txt ]; then
  ev r3f4 && { echo "task 1917: the row of R3's forward 4 (half precision, fp32 and device, with the final latent) is posted: the table and the reading are due"; exit 0; }
elif [ -s $P/note-fw-r3-forward4-local.txt ] && [ $(( N - $(stat -c %Y $P/note-fw-r3-forward4-local.txt) )) -ge 2700 ]; then
  ev r3f4 && { echo "task 1917: the row of R3's forward 4, half precision against fp32, was posted 45 minutes ago and the device-against-half cell is still out: the table and the reading are due"; exit 0; }
fi
[ -e $R/7644/t1917-fw3-r3.rc ] && [ -e $R/7644/t1917-fw3-twin.rc ] && [ -e $R/7644/t1917-r5c2.rc ] && [ -e $R/7630/t1917-r5d.rc ] && [ -e $R/7596/t1917-sheetw.rc ] \
  && ev all2 && { echo "task 1917: every watcher and sender has ended: the full table is due"; exit 0; }
exec bash tt-project/t1917/wake1917c.sh $SOFT 0
