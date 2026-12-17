#!/bin/bash
# Task 2021 on FastH3's lane of yyz2-c21u08: stage the tree of the code commit and the job files, then send one job
# through tt-buddy's broker (send.sh runs device-lint.sh and `ttp occupancy` itself), and bring its rows back.
#   bash chain2021.sh <commit> <job: web|p43|f31> [try]     (launch: ttp detach t2021-<job> --step none --idle-ok ...)
# Order 6976: until 19:45 PST of 12-16 a queued job of task 2035 goes first; this chain waits until it has started.
# Exit: the job's code (0 done, 7 out of time: send again as the next try, 6 failed), 3 staging failed, 75 no status read.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
C=${1:?commit}; J=${2:?job}; N=${3:-1}; T12=$(git rev-parse --short=12 "$C") || exit 2
H=tt-project/t2021; B=yyz2-c21u08; L=/mnt/raid/smarton/fasth3-c21u08; D=/home/smarton/fasth3/data/t2021
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*"; }
if ! timeout 60 $SSH $B "test -s $L/tree-$T12/COMMIT"; then
  bash tt-project/t1593/stage1593.sh tree "$C" 91b739f8f40b || { say "the tree stage failed"; exit 3; }
fi
bash $H/stage2021-box.sh $T12 || { say "the job stage failed"; exit 3; }
w=0
while [ "$(date +%s)" -lt 1797479100 ]; do
  q=$(timeout 60 $SSH $B "tt-device-mcp status 2>&1 | sed -n '/^QUEUED/,/^RECENT/p' | grep -c t2035")
  case "$q" in 0) break ;; '') say "no broker status read"; exit 75 ;; esac
  w=$((w + 1)); say "a job of task 2035 is queued: waiting ($w)"
  sleep 60
done
[ $w = 0 ] || say "waited $w min for task 2035's job"
say "send $J-$N on tree $T12"
BROKER_BOX_QUIET=1 tt-project/harness/templates/broker-box/send.sh run $B 2021 $J-$N 570 "ErosMax 10 s: host and device overlap unset, on, off from the same noise ($J)" -- bash $L/t2021/job/run2021-box.sh 570 $J-$N - $T12
c=$?; r=$(sed -n '1s/^RC \([0-9]*\) .*/\1/p' $H/broker/$J-$N.rec 2> /dev/null); c=${r:-$c}
mkdir -p $D/out/$J
rsync -a --max-size=50m --exclude='check/' --exclude='clip-*' --exclude='ykeys-*' --exclude='audio-*' -e "$SSH" $B:$L/t2021/out/$J/ $D/out/$J/ || say "the copy back failed"
say "$J-$N: code $c ($(sed -n '1p' $H/broker/$J-$N.rec 2> /dev/null | cut -c1-80)), rows here $(grep -c . $D/out/$J/rows.jsonl 2> /dev/null)"
exit $c
