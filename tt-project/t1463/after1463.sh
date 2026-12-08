#!/bin/bash
# after1463.sh [<chain, default c1463a> [<post label, default 1>]]: waits for the chain to end, then runs the measure
# script post1463.sh <label> on what it left (label 1: job 1's arms M-dev, M-host, M-dev2 and the read-back; label 2:
# the swaps' jobs of chain c1463b, rows under /home/smarton/fasth3/data/t1463/post2). CPU only (post1463.sh runs each
# step through fasth3-cpu); no device.
D=$(cd "$(dirname "$0")" && pwd); Q=/home/smarton/fasth3/data/t1463
C=${1:-c1463a}; K=${2:-1}
n=0
while [ ! -e $D/$C.done ] && [ $n -lt 1440 ]; do n=$((n + 1)); sleep 30; done
[ -e $D/$C.done ] || { echo "after1463: chain $C not done after 12 h"; exit 3; }
echo "after1463: chain $C ended rc=$(cat $D/$C.done) $(TZ=America/Los_Angeles date '+%H:%M PST')"
bash $D/post1463.sh $K; rc=$?
echo "after1463: post1463 $K rc=$rc $(TZ=America/Los_Angeles date '+%H:%M PST')"
S=$Q/post/measure.out; [ "$K" = 1 ] || S=$Q/post$K/summary.txt
ttp progress report result --key post1463-$K "chain $C measured, rc=$rc: $(head -c 400 $S 2>/dev/null)" || true
exit $rc
