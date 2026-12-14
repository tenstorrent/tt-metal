#!/bin/bash
# t1814: one hold of the box's lock for the stage and the one device job of the landing head. One turn in the lock's
# queue instead of two: FastH3's jobs on this box end at 20:45 PST 12-13, and two turns may not fit before that.
# Usage: go1814.sh [label] [procs file name]. Runs from where it lies (a copy outside the worktree, so the worktree
# can change branch for the push meanwhile).
# Launched detached: ttp detach go1814b --idle-ok "waits on the yyz2-d30u08 lock" -- <folder>/go1814.sh
HERE=$(cd "$(dirname "$0")" && pwd); BOX=yyz2-d30u08; TTP=${TTP:-ttp}
if [ "$1" = _held ]; then
  LABEL=${2:-wu1}; PF=${3:-job.procs}
  [ $(date +%s) -lt $(date -u -d "2026-12-14 04:33" +%s) ] || { echo "go1814: past 20:33 PST, not started"; exit 4; }
  $HERE/stage1814.sh || { rc=$?; echo "go1814: stage rc=$rc"; exit $rc; }
  T1814_SENDS=1 T1814_BUSY_TRIES=1 $HERE/chain1814.sh $BOX $LABEL $HERE/$PF
  exit $?
fi
# the stage's and the chain's own `ttp lock` calls nest inside this hold and just run
exec $TTP lock --timeout 0 $BOX -- $HERE/go1814.sh _held "$@"
