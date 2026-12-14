#!/bin/bash
# t1803: stage under the box's CPU lock (never beside a device job), then the one device job of the landing head.
# Launched detached: ttp detach go1803 --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1803/go1803.sh
cd "$(dirname "$0")/../.." || exit 3
BOX=yyz2-d30u08; TTP=${TTP:-ttp}; k=0
while :; do
  k=$((k + 1)); $TTP lock --cpu --timeout 600 $BOX -- tt-project/t1803/stage1803.sh; rc=$?
  [ $rc = 75 ] && [ $k -lt 10 ] || break
  echo "go1803: the box's lock is busy (75), stage try $k"; sleep 60
done
[ $rc = 0 ] || { echo "go1803: stage rc=$rc"; exit $rc; }
T1803_SENDS=1 T1803_BUSY_TRIES=8 tt-project/t1803/chain1803.sh $BOX lh1 tt-project/t1803/job1.procs
