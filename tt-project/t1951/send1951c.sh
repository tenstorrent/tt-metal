#!/bin/bash
# Task 1951: the yyz2-c21u08 route (order 6516: this box first). Only through tt-buddy's broker with
# templates/broker-box/send.sh (device-lint, ttp occupancy, -t 600 --preemptable, budget 570 s; never a direct run).
#   send1951c.sh usable   exit 0: the box answers, the kit is staged there and no stream holds the box
#   send1951c.sh send     a warm-up job (both processes, untimed clips only; no timed row comes from it), then the timed
#                         job with BROKER_BOX_QUIET=1: floor off and floor on in the same job, seeds 42-44
# A job that stopped on time (7) is sent once more under a new tag (a new folder on the box). After each job its rows,
# logs, clips and key planes come back to <data>/out/<tag> and, for the timed job, the QUIET row to its QUIET file.
# <data>/timed.final names the folder the table is made from. Task 1946's staging on the box is only read.
set -uo pipefail
MODE=${1:?usable|send}
Q=/home/smarton/fasth3/data/t1951; H=/home/smarton/fasth3/tt-metal/tt-project/harness; BOX=yyz2-c21u08
T=/mnt/raid/smarton/fasth3-c21u08; RQ=$T/t1951
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
export BROKER_BOX_STATE=$Q/broker
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') c21: $*" | tee -a $Q/chain-steps.log; }
case $MODE in
usable)
  timeout 40 $SSH -n $BOX "test -s $RQ/job.env && bash $RQ/job/job1951c.sh x check > /dev/null" || exit 1
  timeout 40 $H/bin/ttp occupancy $BOX --step test > /dev/null 2>&1 || exit 1
  exit 0 ;;
send) ;;
*) echo "send1951c.sh usable | send" >&2; exit 2 ;;
esac
mkdir -p $Q/broker $Q/out
one() { # one <tag> <warm|run> <quiet 0|1>: the job's own code (0 done, 7 stopped on time, 6 failed)
  local TAG=$1 M=$2 QT=$3 c n=0 O=$Q/out/$1
  while :; do
    BROKER_BOX_QUIET=$QT bash $H/templates/broker-box/send.sh run $BOX 1951 $TAG 570 "t1951 $M: ErosMax plain first + last, floor off then on" -- \
      bash $RQ/job/job1951c.sh $TAG $M >> $Q/c21-send.log 2>&1; c=$?
    # 75: nothing was sent or the look gave up (occupancy, a HOLD file, no route): the same tag again, a sent job is adopted.
    # A job that itself ended 75 (it opened nothing) is not sent again.
    [ $c = 75 ] && ! grep -qs '^RC 75 ' $Q/broker/$TAG.rec || break
    n=$((n + 1)); [ $n -le 20 ] || break
    sleep 60
  done
  mkdir -p $O
  timeout 900 rsync -a --timeout=60 -e "$SSH" --include='*/' --include='rows.jsonl' --include='run.log' --include='*.mp4' --include='*.npy' \
    --exclude='*' $BOX:$RQ/out/$TAG/ $O/ >> $Q/c21-send.log 2>&1 || say "$TAG: the copy back did not finish"
  timeout 40 $SSH -n $BOX "cat $RQ/jobs/$TAG/RESULT; df -BG --output=avail /mnt/raid | tail -n 1" > $O/RESULT 2>> $Q/c21-send.log
  if [ $QT = 1 ]; then
    timeout 40 $SSH -n $BOX "grep -F 't1951-$TAG' $T/quiet/rows.log | tail -n 1" > $O/QUIET.new 2>> $Q/c21-send.log && [ -s $O/QUIET.new ] && mv $O/QUIET.new $O/QUIET
  fi
  say "$TAG ($M): exit $c, $(cat $Q/broker/$TAG.rec 2> /dev/null | tr '\n' ' '), $(cat $O/*/rows.jsonl 2> /dev/null | grep -c '"kind": "clip"') clip rows, $(tr '\n' ' ' < $O/RESULT 2> /dev/null)"
  $H/bin/ttp progress report result --key c21-$TAG "yyz2-c21u08 job $TAG ($M): exit $c" > /dev/null 2>&1
  return $c
}
rm -f $Q/timed.final
one w1 warm 0; c=$?
[ $c = 7 ] && { one w2 warm 0; c=$?; }
[ $c = 0 ] || [ $c = 7 ] || { say "the warm-up failed (exit $c): no timed job sent"; exit $c; }
one t1 run 1; c=$?; F=t1
[ $c = 7 ] && { one t2 run 1; c=$?; F=t2; }
echo $Q/out/$F > $Q/timed.final
say "ended with exit $c, table from: $Q/out/$F"
exit $c
