#!/bin/bash
# after6367.sh: by hand on the project host, in a worker run, once state/ex2-s45/MOVED exists (author/move6367.sh wrote
# it; ex2 s45 then runs on yyz2-c31u02). It (1) stops the calibration watch calwatch2 of run 7684, which would write
# rows/ex2-s45/FAILED after 8 looks without the render on yyz2-d26u08, and starts calwatch3 with the new box;
# (2) starts the restart waiters (author/rewatch6367.sh) for ex2 s45 and ex2 s46; (3) puts the new jobs in the probe.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; X=$ROOT/tt-project/t1895; TTP=$ROOT/tt-project/harness/bin/ttp; R=$ROOT/tt-project/state/runs
A=/home/smarton/fasth3/data/t1895-author; RUN=${TTP_RUN_DIR:?}; RUN=${RUN##*/}
[ -s $A/state/ex2-s45/MOVED ] || { echo "no MOVED file: nothing done"; exit 3; }
cd $ROOT
$TTP detach --stop $R/7684/calwatch2.rc --why "ex2 s45 moved to yyz2-c31u02 (order 6367): calwatch3 takes over with the new box" 2>&1 | tail -1
timeout 40 $TTP detach --check $R/7684/calwatch2.rc > /dev/null 2>&1; c=$?
[ $c = 1 ] && { echo "STOP: calwatch2 still runs"; exit 4; }
rm -f $A/rows/ex2-s45/.idle
[ -e $A/rows/ex2-s45/FAILED ] && echo "WARNING: rows/ex2-s45/FAILED exists: read it, then remove it"
$TTP detach calwatch3 --idle-ok "waits on a CPU render" -- bash tt-project/t1895/author/calib1895c.sh watch "ex4-s46:yyz2-c21u08 ex2-s45:yyz2-c31u02 ex2-s46:yyz2-d26u08" 2>&1 | head -1
for c in ex2-s45 ex2-s46; do rm -f $A/state/$c/rewatch.done $A/state/$c/rewatch.stop; done
REPIN=1 $TTP detach rewatch-ex2s45 --idle-ok "waits on a CPU render" -- bash tt-project/t1895/author/rewatch6367.sh yyz2-c31u02 ex2 45 0,3,6-31 0,3,20-31,32,35,52-63 ${LOOP45:-0} 2>&1 | head -1
$TTP detach rewatch-ex2s46 --idle-ok "waits on a CPU render" -- bash tt-project/t1895/author/rewatch6367.sh yyz2-d26u08 ex2 46 ${CPUS46:-17-31} ${CPUS46:-17-31} ${LOOP46:-0} 2>&1 | head -1
NAME=$(sed -n 's/.*; \(ref-ex2-s45[a-z0-9-]*\) on yyz2-c31u02.*/\1/p' $A/state/ex2-s45/MOVED); NAME=${NAME:-ref-ex2-s45y}
RUN=$RUN NAME=$NAME python3 - <<'PY'
import os
p='/home/smarton/fasth3/tt-metal/tt-project/t1895/probe1895.sh'; s=open(p).read(); run=os.environ['RUN']; name=os.environ['NAME']
assert s.count('$R/7684/calwatch2.')==2
s=s.replace('$R/7684/calwatch2.','$R/%s/calwatch3.'%run)
old='yyz2-d26u08 7684 ref-ex2-s45x ex2-s45\nyyz2-d26u08 7684 ref-ex2-s46w ex2-s46\n'
assert old in s
s=s.replace(old,'yyz2-c31u02 %s %s ex2-s45\nyyz2-d26u08 %s ref-ex2-s46x ex2-s46\n'%(run,name,run))
add='''# run %(r)s (order 6367): ex2 s45 runs on yyz2-c31u02, ex2 s46 on yyz2-d26u08; each has a restart waiter
# (author/rewatch6367.sh, jobs rewatch-ex2s45 and rewatch-ex2s46): a waiter that has ended without its rewatch.done wakes;
# so does the calibration watch of ex5 s45 (calwatch-ex5s45) when it has ended without that case's eps record.
for c in ex2-s45 ex2-s46; do
  j=rewatch-${c/-/}; [ -e "$R/%(r)s/$j.log" ] || continue
  timeout 40 "$TTP" detach --check "$R/%(r)s/$j.rc" >/dev/null 2>&1; rc=$?
  if [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ] && [ ! -e "${L%%/rows}/state/$c/rewatch.done" ]; then echo "task 1895: the restart waiter $j of run %(r)s has ended (check rc $rc) with $c not done: read its log, start author/rewatch6367.sh again"; exit 0; fi
done
if [ -e "$R/%(r)s/calwatch-ex5s45.log" ] && [ ! -e "$L/ex5-s45/eps.json" ]; then
  timeout 40 "$TTP" detach --check "$R/%(r)s/calwatch-ex5s45.rc" >/dev/null 2>&1; rc=$?
  if [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the calibration watch of ex5 s45 has ended (check rc $rc) without its eps record: read calwatch-ex5s45.log"; exit 0; fi
fi
''' % {'r': run}
key='# the calibration watch of run 7675 (author/calib1895c.sh watch, detached as calwatch)'
assert s.count(key)==1
s=s.replace(key, add+key)
open(p+'.tmp','w').write(s)
PY
chmod --reference=$X/probe1895.sh $X/probe1895.sh.tmp && bash -n $X/probe1895.sh.tmp && mv $X/probe1895.sh.tmp $X/probe1895.sh && echo "probe: calwatch3, the new list lines and the waiters are in"
