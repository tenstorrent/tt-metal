#!/bin/bash
# tt-project/t1870/chain1870.sh: sends task 1870's arms to tt-buddy's broker on yyz2-d30u08, one broker job an arm
# (templates/broker-box/send.sh run: device-lint, occupancy, submit, wait, box-hours row with the real seconds).
# State in tt-project/t1870/broker (a relaunch adopts a sent job and skips a finished try). Stops at the first
# failure (a failed job costs the box a reset and a 4-minute hold: the wake judges before more is sent).
#   ttp detach chain1870 --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1870/chain1870.sh
set -u
cd /home/smarton/fasth3/tt-metal
SEND=tt-project/harness/templates/broker-box/send.sh
BOX=yyz2-d30u08
Q=/mnt/raid/smarton/fasth3-d30u08/t1870
L=tt-project/t1870/broker
mkdir -p $L
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') $*" | tee -a $L/chain.log; }
for ARM in ${ARMS:-v6 t6 v4 t4 p6}; do
  [ ! -e $L/$ARM.done ] || continue
  for try in a b; do
    TAG=$ARM$try
    [ ! -e $L/$TAG.rcseen ] || continue
    n=0
    while :; do
      rc=0
      bash $SEND run $BOX 1870 $TAG 570 "task 1870 arm $ARM try $try: Flash hedgehog first + last (+ voice), dump job" \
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
      75) say "chain stops: nothing opened (75)"; exit 75 ;;
      *) say "chain stops at the first failure"; exit $rc ;;
    esac
  done
done
say "chain ended: done $(ls $L | grep -c '\.done$') of 5 arms"
rc=0
timeout 280 ttp lock --cpu $BOX -- timeout 240 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX \
  "cd $Q/out && nice -n 19 find . -type f ! -name SHA256SUMS ! -name '*.tmp' | sort | nice -n 19 xargs sha256sum > SHA256SUMS.new && mv SHA256SUMS.new SHA256SUMS && wc -l < SHA256SUMS" >> $L/chain.log 2>&1 || rc=$?
say "sums on the box: rc $rc"
exit 0
