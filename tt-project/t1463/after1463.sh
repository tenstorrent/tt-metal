#!/bin/bash
# after1463.sh: waits for chain c1463a (job 1: arms M-dev, M-host, M-dev2 and the read-back) to end, then runs the
# measure script post1463.sh on what it left. CPU only (post1463.sh runs each step through fasth3-cpu); no device.
D=$(cd "$(dirname "$0")" && pwd); Q=/home/smarton/fasth3/data/t1463
n=0
while [ ! -e $D/c1463a.done ] && [ $n -lt 720 ]; do n=$((n + 1)); sleep 30; done
[ -e $D/c1463a.done ] || { echo "after1463: chain c1463a not done after 6 h"; exit 3; }
echo "after1463: chain c1463a ended rc=$(cat $D/c1463a.done) $(TZ=America/Los_Angeles date '+%H:%M PST')"
bash $D/post1463.sh 1; rc=$?
echo "after1463: post1463 rc=$rc $(TZ=America/Los_Angeles date '+%H:%M PST')"
ttp progress report result --key post1463 "job 1 measured, rc=$rc: $(head -c 400 $Q/post/measure.out 2>/dev/null)" || true
exit $rc
