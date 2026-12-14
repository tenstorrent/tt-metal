#!/bin/bash
# t1824: one hold of the box's lock for the stage and the one measure job (which reference is new: pictures, voice,
# both; beside the plain twin). Nothing of ours runs on this box after 20:40 PST 12-13: no start after 20:29 PST.
# Usage: go1824.sh [label] [procs file name]. Runs from where it lies (a copy outside the project root).
# Launched detached: ttp detach go1824 --idle-ok "waits on the yyz2-d30u08 lock" -- <folder>/go1824.sh nr1 job.procs
HERE=$(cd "$(dirname "$0")" && pwd); BOX=yyz2-d30u08; TTP=${TTP:-ttp}
if [ "$1" = _held ]; then
  LABEL=${2:-nr1}; PF=${3:-job.procs}
  [ $(date +%s) -lt $(date -u -d "2026-12-14 04:29" +%s) ] || { echo "go1824: past 20:29 PST, not started"; exit 4; }
  $HERE/stage1824.sh "$PF" || { rc=$?; echo "go1824: stage rc=$rc"; exit $rc; }
  T1824_SENDS=1 T1824_BUSY_TRIES=1 $HERE/chain1824.sh $BOX $LABEL $HERE/$PF
  exit $?
fi
# the stage's and the chain's own `ttp lock` calls nest inside this hold and just run
exec $TTP lock --timeout 0 $BOX -- $HERE/go1824.sh _held "$@"
