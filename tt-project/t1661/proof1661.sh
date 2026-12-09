#!/usr/bin/env bash
# t1661: the device proof of the warm-up change on one lane. Each process is one job of at most 570 s under its own
# take of the lane's lock; its records and logs (no clips, frames or noise) come back to /home/smarton/fasth3/data/t1661.
#   proof1661.sh <box> <tag> (<budget> <label> <plan> <env file under the lane's tasks/>)...
set -u
box=$1; tag=$2; shift 2
case $box in yyz2-d30u08|yyz2-c21u08) ;; *) echo "proof1661: no lane $box"; exit 2 ;; esac
T=/mnt/raid/smarton/fasth3-${box#yyz2-}
D=/home/smarton/fasth3/data/t1661
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
mkdir -p $D/out
n=0
while [ $# -ge 4 ]; do
  n=$((n + 1)); rc=75; try=0
  while [ $rc = 75 ] && [ $try -lt 60 ]; do
    try=$((try + 1))
    if ttp occupancy $box --step test > /dev/null 2>&1; then
      ttp lock $box -- $SSH $box "$T/t1661/job1661.sh flash $tag-$n $1 $2 $3 $4"; rc=$?
    fi
    [ $rc = 75 ] && sleep 30
  done
  echo "PROC $n $2 rc=$rc $(TZ=America/Toronto date '+%H:%M:%S EST')"
  mkdir -p $D/out/$2
  nice -n 19 rsync -a -e "$SSH" --exclude '*.tmp*' --exclude 'frames/' --exclude 'noise/' --exclude '*.rows.npy' \
    --exclude '*.mp4' $box:$T/out/$2/ $D/out/$2/ || echo "FETCH $2 rc=$?"
  shift 4
done
echo "PROOF_END $(TZ=America/Toronto date '+%H:%M:%S EST')"
