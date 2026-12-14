#!/bin/bash
# Task 1886: the before / after jobs of the reference-voice encode check on yyz2-d30u08, one at a time through the
# broker kit (send.sh run: lint, submit, probe, collect, box hours). Jobs are words <cell>-<side>, for example
# `chain1886.sh ref-before fl-before ref-after fl-after`; a finished job is skipped, so the same call resumes.
set -u
cd /home/smarton/fasth3/tt-metal
SEND=tt-project/harness/templates/broker-box/send.sh
BOX=yyz2-d30u08
Q=/mnt/raid/smarton/fasth3-d30u08/t1886
L=tt-project/t1886/broker
mkdir -p $L
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') $*" | tee -a $L/chain.log; }
for JOB in "$@"; do
  CELL=${JOB%-*} SIDE=${JOB#*-} SCRIPT=flash1886.sh
  case $CELL in lx | eros) SCRIPT=voice1886.sh ;; esac
  [ ! -e $L/$JOB.done ] || continue
  for try in a b c; do
    TAG=$CELL-$SIDE-$try
    [ ! -e $L/$TAG.rcseen ] || continue
    n=0
    while :; do
      rc=0
      BROKER_BOX_QUIET=1 bash $SEND run $BOX 1886 $TAG 570 "task 1886 $CELL $SIDE try $try: reference-voice encode check" \
        -- bash $Q/bin/$SCRIPT $CELL $SIDE > $L/$TAG.run.log 2>&1 || rc=$?
      [ $rc = 75 ] && [ ! -s $L/$TAG.job ] && [ $n -lt 20 ] || break # 75 with no job sent: the box is held, look again
      n=$((n + 1))
      sleep 90
    done
    echo $rc > $L/$TAG.rcseen
    say "$JOB try $try: rc $rc ($(tail -n 1 $L/$TAG.run.log | cut -c1-120))"
    case $rc in
      0) touch $L/$JOB.done; break ;;
      7) ;;
      75) say "chain stops: nothing opened (75)"; exit 75 ;;
      *) say "chain stops at the first failure"; exit $rc ;;
    esac
  done
done
say "chain ended: asked $*; done $(ls $L | grep -c '\.done$')"
exit 0
