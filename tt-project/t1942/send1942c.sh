#!/bin/bash
# Task 1942: the yyz2-c21u08 route of the timing job (addendum 23:30 PST 12-15, order o953; arms of message id 6481).
#   send1942c.sh usable       exit 0: the box answers, the kit is staged there and no stream holds the box
#   send1942c.sh send <name>  the timing job, only through tt-buddy's broker (templates/broker-box/send.sh with
#                             BROKER_BOX_QUIET=1: device-lint, ttp occupancy, -t 600 --preemptable, budget 570 s)
# All arms in one job first (p32, vs8, vs). This build's kernels may be cold on the box: a job that stopped on time (7)
# is sent once more under a new tag (a new folder, every arm measured again). If that one stops too: two jobs back to
# back, each with its own plain twin (p32 + vs8, then p32 + vs). The driver cuts repetitions, never arms.
# After each job the rows, the logs and the voice arms' clips come back to <data>/out/time3-j<tag> and the QUIET row to
# its QUIET file; <data>/time3.final names the folder(s) the table is made from. Task 1946's files on the box (build,
# leaf, voice B) are only read.
set -uo pipefail
MODE=${1:?usable|send}; NAME=${2:-tm3}
Q=/home/smarton/fasth3/data/t1942; H=/home/smarton/fasth3/tt-metal/tt-project/harness; BOX=yyz2-c21u08
T=/mnt/raid/smarton/fasth3-c21u08; RQ=$T/t1942; VOICE=$T/t1946/in/voiceB-ref.wav; PLAN=w,w,a,a,a,b
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
export BROKER_BOX_STATE=$Q/broker BROKER_BOX_QUIET=1
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') c21 $NAME: $*" | tee -a $Q/chain-steps.log; }
case $MODE in
usable)
  timeout 40 $SSH -n $BOX "test -s $RQ/job.env && test -s $RQ/job/run1942.sh && test -s $RQ/job/drive1942.py && test -s $VOICE" || exit 1
  timeout 40 $H/bin/ttp occupancy $BOX --step test > /dev/null 2>&1 || exit 1
  exit 0 ;;
send) ;;
*) echo "send1942c.sh usable | send <name>" >&2; exit 2 ;;
esac
one() { # one <tag> <plain arms> <voice arms>: the job's own code (0 done, 7 stopped on time, 6 failed)
  local TAG=$1 PA=$2 VA=$3 c n=0 O=$Q/out/time3-j$1
  while :; do
    bash $H/templates/broker-box/send.sh run $BOX 1942 $TAG 570 "t1942 timing $PA $VA" -- \
      bash $RQ/job/run1942.sh 570 time3 $PA $VA plan=$PLAN $VOICE >> $Q/c21-send.log 2>&1; c=$?
    # 75: nothing was sent or the look gave up (occupancy, a HOLD file, no route): the same tag again, a sent job is adopted.
    # A job that itself ended 75 (it opened nothing) is not sent again.
    [ $c = 75 ] && ! grep -qs '^RC 75 ' $Q/broker/$TAG.rec || break
    n=$((n + 1)); [ $n -le 20 ] || break
    sleep 60
  done
  mkdir -p $O
  timeout 900 rsync -a --timeout=60 -e "$SSH" --include='*/' --include='rows.jsonl' --include='run-*.log' --include='voice*/clip-*.mp4' \
    --exclude='*' $BOX:$RQ/out/time3-j$TAG/ $O/ >> $Q/c21-send.log 2>&1 || say "$TAG: the copy back did not finish"
  timeout 40 $SSH -n $BOX "grep -F 't1942-$TAG' $T/quiet/rows.log | tail -n 1" > $O/QUIET.new 2>> $Q/c21-send.log && [ -s $O/QUIET.new ] && mv $O/QUIET.new $O/QUIET
  say "$TAG ($PA + $VA): exit $c, $(cat $Q/broker/$TAG.rec 2>/dev/null | tr '\n' ' '), $(cat $O/*/rows.jsonl 2>/dev/null | grep -c '"kind": "clip"') clip rows"
  $H/bin/ttp progress report result --key c21-$TAG "yyz2-c21u08 job $TAG ($PA + $VA): exit $c" > /dev/null 2>&1
  return $c
}
rm -f $Q/time3.final
one c1 p32 vs8,vs; c=$?; F=c1
[ $c = 7 ] && { one c2 p32 vs8,vs; c=$?; F=c2; }
if [ $c = 0 ]; then echo $Q/out/time3-j$F > $Q/time3.final
elif [ $c = 7 ]; then
  say "all arms did not fit one 570 s job twice: two jobs back to back, each with its own plain twin"
  one c3 p32 vs8; a=$?
  one c4 p32 vs; c=$?
  printf '%s\n' $Q/out/time3-jc3 $Q/out/time3-jc4 > $Q/time3.final
  [ $a = 0 ] || c=$a
else echo $Q/out/time3-j$F > $Q/time3.final
fi
say "ended with exit $c, table from: $(tr '\n' ' ' < $Q/time3.final)"
exit $c
