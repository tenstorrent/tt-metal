#!/bin/bash
# tt-project/t1870/chain1870s.sh: the seeds job of 12-14 (follow-up 21466): the hedgehog first + last + voice arm and its
# twin at seeds 43 and 44, 6 forwards first, then 4, one broker job an arm on yyz2-d30u08 through tt-buddy's broker
# (templates/broker-box/send.sh run: device-lint, occupancy, submit, wait, box-hours row). No box lock of ours.
# State in tt-project/t1870/broker (a relaunch adopts a sent job and skips a finished try). Stops at the first failure.
#   ttp detach chain1870s --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1870/chain1870s.sh
set -u
cd /home/smarton/fasth3/tt-metal
SEND=tt-project/harness/templates/broker-box/send.sh
BOX=yyz2-d30u08
Q=/mnt/raid/smarton/fasth3-d30u08/t1870
L=tt-project/t1870/broker
LIST=${ARMS:-v6s43 t6s43 v6s44 t6s44 v4s43 t4s43 v4s44 t4s44}
mkdir -p $L
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') $*" | tee -a $L/chain.log; }
for ARM in $LIST; do
  [ ! -e $L/$ARM.done ] || continue
  for try in a b; do
    TAG=$ARM$try
    [ ! -e $L/$TAG.rcseen ] || continue
    n=0
    while :; do
      rc=0
      bash $SEND run $BOX 1870 $TAG 570 "task 1870 arm $ARM try $try: Flash hedgehog first + last (+ voice), seeds job" \
        -- bash $Q/bin/arm1870.sh $ARM > $L/$TAG.run.log 2>&1 || rc=$?
      [ $rc = 75 ] && [ ! -s $L/$TAG.job ] && [ $n -lt 20 ] || break # 75 with no job sent: the box is held, look again
      n=$((n + 1))
      sleep 90
    done
    echo $rc > $L/$TAG.rcseen
    say "arm $ARM try $try: rc $rc ($(tail -n 1 $L/$TAG.run.log | cut -c1-120))"
    case $rc in
      0) touch $L/$ARM.done; break ;;
      7) ;;
      75) say "seeds chain stops: nothing opened (75)"; exit 75 ;;
      *) say "seeds chain stops at the first failure"; exit $rc ;;
    esac
  done
done
n=0
for ARM in $LIST; do [ ! -e $L/$ARM.done ] || n=$((n + 1)); done
say "seeds chain ended: done $n of $(echo $LIST | wc -w) arms"
exit 0
