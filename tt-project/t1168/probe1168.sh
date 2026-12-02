#!/bin/bash
# retry_when of task 1168 (jobs detached from run 4259: seq = the jobs, own = the watcher). Read-only. Exit 0 (a run
# is needed) when
#  - a detached job is lost, or a chain ended with a failure code;
#  - the watcher ended (every pair is in the chat by script, or the sequence ended, or its 8 h passed);
#  - a pair has been in the chat by script for 75 minutes with its stills not read ($S/read/<pair> missing).
# The run that handles one of these writes $S/seen/<what> (or $S/read/<pair>), so it wakes once for each.
D=/home/smarton/fasth3/tt-metal/tt-project/t1168
S=/home/smarton/fasth3/data/t1168/own
R7=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4259
for f in $R7/seq.lost $R7/own.lost; do
  n=$(basename $f)
  if [ -e $f ] && [ ! -e $S/seen/$n ]; then echo "task 1168: detached job ${n%.lost} is lost"; exit 0; fi
done
for c in a b c d e; do
  if [ -s $D/$c.done ] && [ "$(cat $D/$c.done)" != 0 ] && [ ! -e $S/seen/$c.done ]; then
    echo "task 1168: chain $c ended with code $(cat $D/$c.done)"; exit 0; fi
done
if [ -e $R7/own.rc ] && [ ! -e $S/seen/own.rc ]; then echo "task 1168: the watcher ended (rc $(cat $R7/own.rc))"; exit 0; fi
unread=; oldest=0
for t in $S/told/*; do
  [ -e "$t" ] || continue
  n=$(basename $t); [ -e $S/read/$n ] && continue
  unread="$unread $n"; m=$(stat -c %Y $t); { [ $oldest = 0 ] || [ $m -lt $oldest ]; } && oldest=$m
done
if [ -n "$unread" ] && [ $(( $(date +%s) - oldest )) -ge 4500 ]; then echo "task 1168: in the chat by script for 75 minutes, stills not read yet:$unread"; exit 0; fi
echo "task 1168: waits on blx04's line: told $(ls $S/told 2>/dev/null | tr '\n' ' '); read $(ls $S/read 2>/dev/null | tr '\n' ' '); chains ended: $(cd $D && ls a.done b.done c.done d.done e.done 2>/dev/null | tr '\n' ' '); $(tail -n 1 $R7/seq.log 2>/dev/null | cut -c1-110)"
exit 1
