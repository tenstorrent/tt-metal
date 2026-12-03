#!/bin/bash
# all1243.sh: the blx04 jobs of task #1243 (the user's order, message id 2825), at most 3 in all, each 600 s preemptable.
# MINIMAX_H3_DYNAMIC_LENGTH is read once when the pipeline is built, so each value has its own job and process:
#   chain c1243a, label dl0: the value 0 (as serving sends it); chain c1243b, label dl1: the value 1 (tt-metal main's).
# Both jobs take their place in the broker's line at once. Each renders, from the same start noise, the start-picture
# clip at 6 and at 4 forwards, then both again (-r2: the steady clips of the process and the bit-repeat check).
# The third job is decided here, after both ended, so the cap of 3 holds without a race:
#   an arm that failed (not a clock stop or a preempt), a device fault or no job at all: no third job, a person or the
#   task's next run reads the logs first; dl0 stopped with part of its plan kept: dl0 renders the rest; else dl1 runs
#   again with two more clips (-r3): the rest of its plan if any is left, and a second first-clip-after-load at the
#   value 1, this time with the kernels of job b in the cache.
# No measure runs here. Writes all1243.done (the wait's marker) with one line of what ran.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1243
PLAN=ex4s-10-f6-eu-s44,ex4s-10-f4-eu-s44,ex4s-10-f6-eu-s44-r2,ex4s-10-f4-eu-s44-r2
MORE=$PLAN,ex4s-10-f6-eu-s44-r3,ex4s-10-f4-eu-s44-r3
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
kept() { ls $R/out/$1/*.json 2>/dev/null | grep -c . || true; }
rm -f $D/all1243.done
echo "all1243 started $(now)" >> $D/all1243.log
bash $D/chain1243.sh c1243a dl0 $PLAN - 1 >> $D/all1243.log 2>&1 &
pa=$!
sleep 45  # the value-0 job first in the line
bash $D/chain1243.sh c1243b dl1 $PLAN - 1 >> $D/all1243.log 2>&1 &
pb=$!
wait $pa; wait $pb
ra=$(cat $D/c1243a.done 2>/dev/null || echo none); rb=$(cat $D/c1243b.done 2>/dev/null || echo none)
echo "all1243: chain a ended $ra (dl0 $(kept dl0) clips), chain b ended $rb (dl1 $(kept dl1) clips) $(now)" >> $D/all1243.log
third=none; rc=none
ok() { [ "$1" = 0 ] || [ "$1" = 16 ]; }  # 0: plan kept; 16: one job ran and was stopped by the clock or a preempt
if ok "$ra" && ok "$rb" && ! ls $D/*.safety_stop > /dev/null 2>&1; then
  if [ "$ra" = 16 ]; then third="dl0 the rest of its plan"; bash $D/chain1243.sh c1243c dl0 $PLAN - 1 >> $D/all1243.log 2>&1
  else third="dl1 again with two more clips"; bash $D/chain1243.sh c1243c dl1 $MORE - 1 >> $D/all1243.log 2>&1; fi
  rc=$(cat $D/c1243c.done 2>/dev/null || echo none)
fi
line="a=$ra b=$rb third=$third c=$rc dl0=$(kept dl0) dl1=$(kept dl1) jobs=$(cat $D/*.ran 2>/dev/null | sort -u | tr '\n' ' ') $(now)"
echo "all1243 done: $line" >> $D/all1243.log
echo "$line" > $D/all1243.done.tmp && mv $D/all1243.done.tmp $D/all1243.done
