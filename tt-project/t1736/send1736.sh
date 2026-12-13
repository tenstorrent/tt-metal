#!/bin/bash
# t1736, project host side: one device job on yyz2-d35u02 under the lane lock (no broker on that box).
#   bash tt-project/t1736/send1736.sh <tag> <budget s, at most 570> <arm>=<plan> ...
# The log of the box side goes to /home/smarton/fasth3/data/flash-sol/jobs/<tag>.log; exit code = run1736.sh's.
set -uo pipefail
TAG=${1:?tag}; BUDGET=${2:?budget}; shift 2
[ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/flash-sol; BOX=yyz2-d35u02
mkdir -p $D/jobs
# the lane's gate (lanes file, task 1731): a Quad test that holds or wants the box, occupancy, ssh
$P/t1731/gate1731.sh > $D/jobs/$TAG.gate 2>&1 || { echo "send1736: gate1731.sh says not now: $(tail -n 1 $D/jobs/$TAG.gate | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
t0=$(date +%s)
ttp lock --timeout 600 $BOX -- timeout $((BUDGET + 45)) ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=4 $BOX /mnt/raid/smarton/fasth3-d35u02/bin/run1736.sh "$TAG" "$BUDGET" "$@" > $D/jobs/$TAG.log 2>&1
rc=$?
echo "send1736: $TAG rc $rc after $(($(date +%s) - t0)) s" >> $D/jobs/$TAG.log
tail -n 6 $D/jobs/$TAG.log | cut -c1-240
[ $rc = 75 ] || $P/harness/bin/fasth3-box-hours add $BOX 1736 $(($(date +%s) - t0)) "Flash 10 s stock, Sol on all 6 forwards, LoFi 3-6 (job $TAG)" > /dev/null 2>&1
exit $rc
