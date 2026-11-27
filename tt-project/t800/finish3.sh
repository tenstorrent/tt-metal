#!/bin/bash
# t800 finish3.sh: gather what the stage driver t800-stage5 left, for the wake that judges it. Changes nothing
# but JOBS.md (submit.sh jobs rewrites and commits it).
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t800; R=tt-project/state/runs/3070
echo "== driver rc: $(cat $R/t800-stage5.rc 2>&1)"; tail -40 $R/t800-stage5.log | cut -c1-400
for f in $T/stage-*.verdict $T/check-*.run $T/warm-*.run $T/stage-*.run; do echo "== $f: $(cat $f)"; done
echo "== moves.log"; tail -30 $T/moves.log 2>&1
echo "== exabox"
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn ssh 'F=/data/smarton/fasth3; ls -l $F/nodes/*.ok $F/nodes/*.fit $F/long-repeat.on 2>&1
  grep -E "name=stage(-warm|-check)?-a0[69]u0[28]" $F/alloc.log | tail -20; grep -w move $F/alloc.log | tail -20
  squeue -u smarton -o "%i %j %T %N %M %l %V"; sinfo -N -n bh-glx-120-a06u08,bh-glx-120-a07u02,bh-glx-120-a07u08 -o "%N %T %E"'
tt-project/exabox/submit.sh jobs 2>&1 | tail -3
tt-project/harness/bin/tp-commit --check 2>&1 | tail -10
