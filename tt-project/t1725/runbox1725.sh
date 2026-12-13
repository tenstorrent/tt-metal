#!/bin/bash
# t1725, box side (yyz2-d30u08): one hold of the box = one call; it runs job1725.sh bodies one after another.
#   runbox1725.sh <tag> <budget s, at most 570> pair|srv <base tree 12 hex> <head tree 12 hex> [keepdone]
#   runbox1725.sh <tag> <budget s> case <head tree 12 hex>
# pairdef, srvdef, casedef (second chain, 12-13): the same with keep_audio_encoder left at the tree's default and
#   out folders of their own.
# pair: both arms with keep_audio_encoder, plan wa65-s42,a5-s42,a8-s42,a5-s42,anc-s42 (an untimed warm-up clip, a new
#   5 s and a new 8 s soundtrack, the 5 s one again, the twin without sound). srv: wanc-s42,a8-s42,anc-s42.
# Without keepdone both arms run in this hold (unless both are done); with it a done arm stays. An unfinished arm is
# set aside (<label>.part<epoch>) before its rerun: a timed row never comes from a resumed process.
# Exit: 0 done, 7 out of time (send it again), 75 busy, 4 chips missing, 6 failed. TERM is passed on to the body.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1725
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "runbox1725: this is $(hostname -s), not yyz2-d30u08"; exit 2; }
TAG=${1:?tag}; BUDGET=${2:?budget}; WHAT=${3:?pair, srv or case}
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -le 570 ] || { echo "budget at most 570 s"; exit 2; }
START=$(date +%s); CHILD=
mkdir -p $Q/jobs $Q/out; echo $$ > $Q/jobs/run-$TAG.pid
trap 'echo $? > $Q/jobs/run-$TAG.rc' EXIT
trap '[ -n "$CHILD" ] && kill -TERM $CHILD 2> /dev/null' TERM HUP INT
say() { echo "runbox1725 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
run() {
  local rc
  $Q/job1725.sh "$@" & CHILD=$!
  wait $CHILD; rc=$?
  while kill -0 $CHILD 2> /dev/null; do wait $CHILD; rc=$?; done
  CHILD=; return $rc
}
aside() { if [ -e $1 ] && [ ! -e $1/done ]; then mv $1 $1.part$(date +%s); fi; }
map() { case $1 in 0|7|75|4) return $1 ;; *) return 6 ;; esac; }
case $WHAT in
case|casedef)
  HEAD=${4:?head tree}; O=$Q/out/$WHAT-head
  [ -e $O/done ] && { say "$WHAT-head is done"; exit 0; }
  aside $O
  run case $TAG-case $BUDGET $WHAT-head $HEAD; map $?; exit $?
  ;;
pair|srv|pairdef|srvdef|srv4def|srvwdef|srvw2def|srvw3def|srvw4def)
  K=keep; [ $WHAT = ${WHAT%def} ] || K=
  BASE=${4:?base tree}; HEAD=${5:?head tree}; KD=${6:-}
  case ${WHAT%def} in
    pair) PLAN=wa65-s42,a5-s42,a8-s42,a5-s42,anc-s42 ;;
    srv4) PLAN=wanc-s42,a8-s42,anc-s42,a5-s42 ;;  # the fourth clip: the worker's second new soundtrack
    srvw|srvw2|srvw3|srvw4) PLAN=wanc-s42,a8-s42,a5-s42,a8-s42,anc-s42 ;;  # warmup(rungs=...) at load, then the five clips of the 00:42 PST decision
    *) PLAN=wanc-s42,a8-s42,anc-s42 ;;
  esac
  if [ "$KD" != keepdone ] && ! { [ -e $Q/out/$WHAT-base/done ] && [ -e $Q/out/$WHAT-head/done ]; }; then
    for a in base head; do [ -e $Q/out/$WHAT-$a ] && mv $Q/out/$WHAT-$a $Q/out/$WHAT-$a.part$(date +%s); done
  fi
  for a in base head; do
    O=$Q/out/$WHAT-$a; if [ $a = base ]; then tree=$BASE; else tree=$HEAD; fi
    [ -e $O/done ] && { say "$WHAT-$a is done"; continue; }
    aside $O
    left=$((START + BUDGET - $(date +%s)))
    [ $left -ge 150 ] || { say "$WHAT-$a: $left s left of this hold, not started"; exit 7; }
    say "$WHAT-$a: tree $tree, $left s left, 1-min load $(cut -d' ' -f1 /proc/loadavg), free mem $(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo) G"
    run run $TAG-$a $left $WHAT-$a $tree $PLAN $K; rc=$?
    [ $rc = 0 ] || { say "$WHAT-$a: job1725.sh rc $rc"; map $rc; exit $?; }
  done
  say "$WHAT: both arms done"; exit 0
  ;;
*) echo "pair, srv or case"; exit 2 ;;
esac
