#!/bin/bash
# t1739 (copy of t1736/send1736.sh), project host side: one device job on yyz2-d35u02 under the lane lock (no broker on that box).
#   bash tt-project/t1739/sendfl1739.sh <tag> <budget s, at most 570> <arm>=<plan> ...
# The box side (run1739.sh) runs detached from the connection and writes its log and exit code in the lane's jobs/
# folder; this side reads the exit code every 20 s inside the lock hold (job a: the connection dropped after 295 s,
# the Sol arm ended on the box, the arm after it never started). Log copy: /home/smarton/fasth3/data/flash-sol/jobs/<tag>.log.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1739/flash; BOX=yyz2-d35u02
T=/mnt/raid/smarton/fasth3-d35u02; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
if [ "${1:-}" != --held ]; then
  TAG=${1:?tag}; BUDGET=${2:?budget}
  [ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
  mkdir -p $D/jobs
  # the lane's gate (lanes file, task 1731): a Quad test that holds or wants the box, occupancy, ssh
  $P/t1731/gate1731.sh > $D/jobs/$TAG.gate 2>&1 || { echo "sendfl1739: gate1731.sh says not now: $(tail -n 1 $D/jobs/$TAG.gate | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 75; }
  exec ttp lock --timeout 600 $BOX -- bash $P/t1739/sendfl1739.sh --held "$@"
fi
shift; TAG=$1; BUDGET=$2; shift 2
t0=$(date +%s); rc=
# stage this task's box-side files inside the lock hold: run1739.sh, job1739.sh (job1736.sh with the driver name changed)
# and drive_flash1739.py (task 1736's driver with seeds 46 and 47 added to its clip-name check); files only
tar -C $P/t1739 -cf - run1739.sh job1739.sh drive_flash1739.py | timeout 60 $S $BOX "mkdir -p $T/tmp1739 && tar -C $T/tmp1739 -xf - && chmod +x $T/tmp1739/run1739.sh $T/tmp1739/job1739.sh && mv $T/tmp1739/run1739.sh $T/tmp1739/job1739.sh $T/bin/ && mv $T/tmp1739/drive_flash1739.py $T/in/ && rmdir $T/tmp1739 && echo staged" > $D/jobs/$TAG.stage 2>&1
grep -q staged $D/jobs/$TAG.stage || { echo "sendfl1739: $TAG files not staged: $(head -n 2 $D/jobs/$TAG.stage | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
timeout 40 $S $BOX "rm -f $T/jobs/run1739-$TAG.rc; setsid nohup $T/bin/run1739.sh $TAG $BUDGET $* > $T/jobs/run1739-$TAG.log 2>&1 < /dev/null & echo started" > $D/jobs/$TAG.start 2>&1
grep -q started $D/jobs/$TAG.start || { echo "sendfl1739: $TAG not started: $(head -n 2 $D/jobs/$TAG.start | cut -c1-200)" | tee $D/jobs/$TAG.log; exit 255; }
while [ $(date +%s) -lt $((t0 + BUDGET + 90)) ]; do
  sleep 20
  rc=$(timeout 25 $S $BOX "cat $T/jobs/run1739-$TAG.rc 2> /dev/null" 2> /dev/null | head -n 1)
  case $rc in ''|*[!0-9]*) rc= ;; *) break ;; esac
done
timeout 40 $S $BOX "cat $T/jobs/run1739-$TAG.log" > $D/jobs/$TAG.log 2>&1
echo "sendfl1739: $TAG rc ${rc:-none read} after $(($(date +%s) - t0)) s" >> $D/jobs/$TAG.log
tail -n 6 $D/jobs/$TAG.log | cut -c1-240
$P/harness/bin/fasth3-box-hours add $BOX 1739 $(($(date +%s) - t0)) "Flash 10 s text, stock and first-forward-dense Sol arm, seeds 44-47 (job $TAG)" > /dev/null 2>&1
exit ${rc:-255}
