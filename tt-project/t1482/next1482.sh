#!/bin/bash
# t1482: the step after blx04 job 111 (chain jn) on the rebased landing head (LAND.sha, 7e2d14559ea1): compare its
# clips with job 012's (scratch/comparerebase1482.py, CPU only, through fasth3-cpu); on its pass write rebase.pass
# and start the push (push.sh). Run by a worker run. Safe to run twice.
# Exit 0: push started or already recorded: hand off waiting on push-probe.sh (waiting-on-push.json).
# 1: the chain has not ended. 3: the chain or the compare failed: read rebase.out and the job's log, then judge.
# Others: push.sh's.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t1482; D=$W/tt-project/t1482; S=/home/smarton/fasth3/data/t1482
HEAD=$(head -c 40 $D/LAND.sha)
[ -e $D/jn.done ] || { echo "chain jn has not ended"; exit 1; }
[ "$(head -c 1 $D/jn.done)" = 0 ] || { echo "chain jn ended rc $(cat $D/jn.done):"; tail -3 $D/jn.results; exit 3; }
if [ "$(head -c 40 $S/rebase.pass 2>/dev/null)" != "$HEAD" ]; then
  $P/tt-project/harness/bin/fasth3-cpu $P/python_env/bin/python $W/scratch/comparerebase1482.py > $S/rebase.out 2>&1; rc=$?
  tail -1 $S/rebase.out
  [ $rc = 0 ] && grep -q "^REBASE1482 pass head ${HEAD:0:12}" $S/rebase.out || { echo "compare rc $rc: see $S/rebase.out"; exit 3; }
  echo $HEAD > $S/rebase.pass.new && mv $S/rebase.pass.new $S/rebase.pass
fi
exec bash $D/push.sh
