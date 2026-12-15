#!/bin/bash
# task 1917: wake probe after run 7650. wake1917e.sh <hard cap, unix seconds>.
# Exit 0 = wake (the line says why), 1 = not yet. Read-only. It replaces wake1917d.sh: the events of runs 7574-7644
# are handled (R3 forward 4, the feed check, the old sheet waiters). What is still out:
#   t1917-fw3-twin (run 7644, watchfw1917b.sh): the fl107 half-precision bar, forwards 3 and 4 with the final latent;
#   t1917-r5c2 (run 7644, r5c2.sh behind the fl243 sender r5c of run 7596): device job r6a and its row;
#   t1917-sheet3 (run 7650, sheetnow1917.sh): the sheet's third column and R3's pixel row.
# Wake: one of them ended with a code other than 0 or is gone, all three have ended, or the hard cap is reached.
# An event the next run has handled is switched off with: touch /home/smarton/fasth3/private/t1917/wake-state-b/seen-<event>
set -u
cd /home/smarton/fasth3/tt-metal || exit 0
HARD=${1:-0}; P=/home/smarton/fasth3/private/t1917; ST=$P/wake-state-b; R=tt-project/state/runs; N=$(date +%s)
ev() { [ ! -e $ST/seen-$1 ]; }
[ "$HARD" -gt 0 ] && [ $N -ge "$HARD" ] && { echo "task 1917: the hard time cap of the wait is reached"; exit 0; }
e=0
for x in $R/7644/t1917-fw3-twin $R/7644/t1917-r5c2 $R/7650/t1917-sheet3; do
  s=${x##*/t1917-}
  if [ -e $x.rc ]; then
    e=$((e + 1)); c=$(tr -dc 0-9 < $x.rc)
    [ "$c" != 0 ] && ev e-rc-$s && { echo "task 1917: job $s ended with $c: $x.log"; exit 0; }
  elif [ -s $x.started ] && [ ! -d /proc/$(tr -dc 0-9 < $x.started) ]; then
    ev e-dead-$s && { echo "task 1917: job $s is gone with no exit code"; exit 0; }
  fi
done
[ $e = 3 ] && ev e-all && { echo "task 1917: the twin's watcher, the fl243 sender and the sheet job have ended: the full table is due"; exit 0; }
echo "task 1917: waiting on the fl107 half-precision twin (forward 4 about 11:11 PST 12-15), the fl243 row and the sheet job"
exit 1
