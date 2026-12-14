#!/bin/bash
# t1803: stage under the box's CPU lock (never beside a device job), then one device job of the landing head.
# Usage: go1803.sh [label] [procs file name] (default lh2 job2.procs: the confirm job on the head rebased over the
# moved tip; lh1 job1.procs was the first job). Runs from where it lies (a copy outside the worktree, so the worktree
# can change branch for the push meanwhile).
# Launched detached: ttp detach go1803b --idle-ok "waits on the yyz2-d30u08 lock" -- <folder>/go1803.sh
HERE=$(cd "$(dirname "$0")" && pwd); LABEL=${1:-lh2}; PF=${2:-job2.procs}
BOX=yyz2-d30u08; TTP=${TTP:-ttp}; k=0
while :; do
  k=$((k + 1)); $TTP lock --cpu --timeout 600 $BOX -- $HERE/stage1803.sh; rc=$?
  [ $rc = 75 ] && [ $k -lt 10 ] || break
  echo "go1803: the box's lock is busy (75), stage try $k"; sleep 60
done
[ $rc = 0 ] || { echo "go1803: stage rc=$rc"; exit $rc; }
T1803_SENDS=1 T1803_BUSY_TRIES=8 $HERE/chain1803.sh $BOX $LABEL $HERE/$PF
