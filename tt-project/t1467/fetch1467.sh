#!/bin/bash
# FastH3 task 1467: one clip of the broker lane (job1467.sh clip, output root out/srvb) from yyz2-d35u08 back to
# blx04: its record and picked frames, about 4 MB, never the 376 MB yuv (the link carries about 0.5 MB/s and slows
# logins to every Beanfield box while a copy runs: one copy at a time). On the box it is CPU only (nice 19, cores
# 16-19, under our own job lock there, so no device job of ours runs beside it). It opens no device.
# 10 s 1344x768 clips only (task 1452's cmp1452.py, as staged in bin/).
#   ttp lock --shared yyz2-d35u08 -- bash tt-project/t1467/fetch1467.sh PLAN [OUT_DIR]
#   output: OUT_DIR/srv-PLAN.npz (frames 0, 8, 24, 120, 240, the file's sha256, the window changes) and
#   OUT_DIR/srv-PLAN.json, the clip's record (OUT_DIR default /home/smarton/fasth3/data/t1467/fetch).
#   Rows against a blx04 twin picked the same way:
#   tt-project/harness/bin/fasth3-cpu python -I tt-project/t1452/cmp1452.py rows TWIN.npz OUT_DIR/srv-PLAN.npz PAIR.jpg
# Exit 0 fetched, 2 bad arguments, 5 a step failed 3 times (a job of ours on the box, the bridge, no such clip).
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project/harness/bin; BOX=yyz2-d35u08; T=/mnt/raid/smarton/fasth3-dev1452
PLAN=${1:?plan token, e.g. ex4fl-10-f4-eu-s44}; D=${2:-/home/smarton/fasth3/data/t1467/fetch}
case $PLAN in *[!a-z0-9-]*) echo "plan: one token of a-z, 0-9 and -"; exit 2 ;; esac
case $D in /home/smarton/fasth3/data/*) ;; *) echo "OUT_DIR: a folder under /home/smarton/fasth3/data"; exit 2 ;; esac
case $D in *..*) echo "OUT_DIR: no .."; exit 2 ;; esac
N=srv-$PLAN
mkdir -p "$D"
three() {  # a step, up to 3 tries 20 s apart (the access bridge drops for under a minute now and then); no call in
  # the minutes of tt-buddy's reach check (minutes ending in 7, 8, 9)
  local i
  for i in 1 2 3; do
    while case $(date +%M) in ?7|?8|?9) true ;; *) false ;; esac; do sleep 15; done
    "$@" && return 0; echo "try $i failed: $1 $2"; sleep 20
  done
  return 1
}
three timeout 280 $P/ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "cd $T && ls -la out/srvb/$N.yuv | cut -c1-110 && flock -n $T/job.lock nice -n 19 taskset -c 16-19 $T/venv/bin/python -I $T/bin/cmp1452.py pick $T/out/srvb/$N.yuv $T/out/pick-b-$N.npz && ls -la $T/out/pick-b-$N.npz | cut -c1-110" < /dev/null || exit 5
three timeout 120 scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/pick-b-$N.npz "$D/$N.npz" || exit 5
three timeout 60 scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/srvb/$N.json "$D/$N.json" || exit 5
ls -la "$D/$N.npz" "$D/$N.json" | cut -c1-140
echo "fetch1467 done $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')"
