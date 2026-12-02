#!/bin/bash
# retry_when of task 1150 (from run 4207). Read-only. Exit 0 (a run is needed) when
#  - a pair is in the chat by script (own1150.sh wrote $S/told/<pair>) and its stills are not read yet (no
#    $S/read/<pair>), once the newest told marker is 4 minutes old (the pairs of one job arrive together);
#  - a detached job is lost, a chain ended with a failure code, or the watcher own2 ended;
#  - 12:15 PST 12-02 has passed without the own-pairs receipt of o439 (due 13:00 PST).
# The run that handles one of these writes $S/seen/<what> (or $S/read/<pair>), so it wakes once for each.
D=/home/smarton/fasth3/tt-metal/tt-project/t1150
S=/home/smarton/fasth3/data/t1150/own
R7=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4207
R3=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4183
for f in $R7/ma.lost $R7/mb.lost $R7/own2.lost $R3/q1.lost $R3/q2.lost $R3/q3.lost $R3/pgs2.lost; do
  n=$(basename $f)
  if [ -e $f ] && [ ! -e $S/seen/$n ]; then echo "task 1150: detached job ${n%.lost} is lost"; exit 0; fi
done
for c in ma mb e0 e1 ox og of oq; do
  if [ -s $D/$c.done ] && [ "$(cat $D/$c.done)" != 0 ] && [ ! -e $S/seen/$c.done ]; then
    echo "task 1150: chain $c ended with code $(cat $D/$c.done)"; exit 0; fi
done
if [ -e $R7/own2.rc ] && [ ! -e $S/seen/own2.rc ]; then echo "task 1150: the watcher own2 ended (rc $(cat $R7/own2.rc))"; exit 0; fi
unread=; newest=0
for t in $S/told/*; do
  [ -e "$t" ] || continue
  n=$(basename $t); [ -e $S/read/$n ] && continue
  unread="$unread $n"; m=$(stat -c %Y $t); [ $m -gt $newest ] && newest=$m
done
if [ -n "$unread" ] && [ $(( $(date +%s) - newest )) -ge 240 ]; then echo "task 1150: in the chat by script, stills not read yet:$unread"; exit 0; fi
if [ "$(date +%s)" -ge "$(TZ=America/Los_Angeles date -d '2026-12-02 12:15' +%s)" ] && [ ! -e $S/receipt-own-pairs ] && [ ! -e $S/seen/deadline ]; then
  echo "task 1150: 12:15 PST passed without the own-pairs receipt (due 13:00 PST)"; exit 0; fi
echo "task 1150: waits on blx04's line: told $(ls $S/told 2>/dev/null | tr '\n' ' '); read $(ls $S/read 2>/dev/null | tr '\n' ' '); chains ended: $(cd $D && ls ma.done mb.done e0.done e1.done ox.done og.done of.done oq.done 2>/dev/null | tr '\n' ' ')"
exit 1
