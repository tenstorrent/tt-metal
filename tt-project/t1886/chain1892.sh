#!/bin/bash
# Task 1892: the shard-edge jobs of the voice encode acceptance on yyz2-d30u08, one at a time through the broker kit
# (send.sh run: lint, submit, probe, collect, box hours booked to task 1892). Jobs are sides of flash1886.sh with cell
# ref: `chain1892.sh edge0a edge0b edge edges`; a finished job is skipped, so the same call resumes.
# A job stopped by the broker for another job (7, early) is sent again; one that ran to its own time limit is not.
set -u
cd /home/smarton/fasth3/tt-metal
SEND=tt-project/harness/templates/broker-box/send.sh
BOX=yyz2-d30u08
Q=/mnt/raid/smarton/fasth3-d30u08/t1886
L=tt-project/t1892/broker
mkdir -p $L
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') $*" | tee -a $L/chain.log; }
for SIDE in "$@"; do
  [ ! -e $L/$SIDE.done ] || continue
  for try in a b c; do
    TAG=ref-$SIDE-$try
    [ ! -e $L/$TAG.rcseen ] || continue
    n=0
    while :; do
      rc=0
      BROKER_BOX_Q=$Q BROKER_BOX_STATE=$L bash $SEND run $BOX 1892 $TAG 570 \
        "task 1892 $SIDE try $try: voice encode acceptance, shard-edge lengths" \
        -- bash $Q/bin/flash1886.sh ref $SIDE > $L/$TAG.run.log 2>&1 || rc=$?
      [ $rc = 75 ] && [ ! -s $L/$TAG.job ] && [ $n -lt 20 ] || break # 75 with no job sent: the box is held, look again
      n=$((n + 1))
      sleep 90
    done
    echo $rc > $L/$TAG.rcseen
    secs=$(sed -n 's/^RC [0-9]* SECONDS \([0-9]*\).*/\1/p' $L/$TAG.run.log | tail -n 1)
    say "$SIDE try $try: rc $rc, ${secs:-?} s ($(tail -n 1 $L/$TAG.run.log | cut -c1-120))"
    case $rc in
      0) touch $L/$SIDE.done; break ;;
      7) [ "${secs:-999}" -lt 480 ] || { say "chain stops: $SIDE ran to its time limit, not sent again as is"; exit 7; } ;;
      75) say "chain stops: nothing opened (75)"; exit 75 ;;
      *) say "chain stops at the first failure"; exit $rc ;;
    esac
  done
  [ -e $L/$SIDE.done ] || { say "chain stops: $SIDE not done after its tries"; exit 6; }
done
say "chain ended: asked $*; done $(ls $L | grep -c '\.done$')"
exit 0
