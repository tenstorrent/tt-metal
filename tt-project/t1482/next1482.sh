#!/bin/bash
# t1482: the step after blx04 job 148 (chain jo) on the landing head (LAND.sha, 3d4f3384d7bf, the second rebase by
# hand): compare its clips with job 111's and the two-pass clip with job 012's decoded frames through the new
# tree's trim (scratch/comparerebase2_1482.py, CPU only, through fasth3-cpu); on its pass write rebase.pass
# and start the push (push.sh). Run by a worker run. Safe to run twice.
# Exit 0: push started or already recorded: hand off waiting on push-probe.sh (waiting-on-push.json).
# 1: the chain has not ended. 3: the chain or the compare failed: read rebase.out and the job's log, then judge.
# Others: push.sh's.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t1482; D=$W/tt-project/t1482; S=/home/smarton/fasth3/data/t1482
HEAD=$(head -c 40 $D/LAND.sha)
[ -e $D/jo.done ] || { echo "chain jo has not ended"; exit 1; }
[ "$(head -c 1 $D/jo.done)" = 0 ] || { echo "chain jo ended rc $(cat $D/jo.done):"; tail -3 $D/jo.results; exit 3; }
if [ "$(head -c 40 $S/rebase.pass 2>/dev/null)" != "$HEAD" ]; then
  $P/tt-project/harness/bin/fasth3-cpu $P/python_env/bin/python $W/scratch/comparerebase2_1482.py > $S/rebase.out 2>&1; rc=$?
  tail -1 $S/rebase.out
  [ $rc = 0 ] && grep -q "^REBASE1482 pass head ${HEAD:0:12}" $S/rebase.out || { echo "compare rc $rc: see $S/rebase.out"; exit 3; }
  echo $HEAD > $S/rebase.pass.new && mv $S/rebase.pass.new $S/rebase.pass
fi
exec bash $D/push.sh
