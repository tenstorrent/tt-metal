#!/bin/bash
# task 1764 (a copy of t1757/both1757.sh with job1764.sh and labels t1764*): both adapter arms in ONE device job on the lane, one process an arm, back to back, same plan and noise.
#   both1764.sh <tag> <plan> <env file under t1757/tasks> [total s, at most 570] [arms, default v13,v12]
# Each arm is job1757.sh with the seconds that are left; an arm that ends 0 or 7 (stopped on time: send the job again,
# clips done stay) lets the next start while 150 s or more are left. Exit: the last arm's code, 7 when an arm did not start.
set -uo pipefail
TAG=${1:?tag}; PLAN=${2:?plan}; ENVF=${3:?env file}; TOTAL=${4:-570}; ARMS=${5:-v13,v12}
case $TOTAL in ''|*[!0-9]*) echo "both1764: total is seconds"; exit 2 ;; esac
[ $TOTAL -le 570 ] || { echo "both1764: at most 570 s"; exit 2; }
D=$(cd "$(dirname "$0")" && pwd); S=$(date +%s); CP=; rc=7
trap '[ -z "$CP" ] || kill -TERM $CP 2> /dev/null' TERM HUP INT
for a in ${ARMS//,/ }; do
  case $a in v12|v13) ;; *) echo "both1764: arm v12 or v13"; exit 2 ;; esac
  left=$((TOTAL - ($(date +%s) - S)))
  if [ $left -lt 150 ]; then echo "both1764: $left s left, arm $a not started (send the job again)"; rc=7; break; fi
  $D/job1764.sh flash $TAG-$a $left t1764$a-served "$PLAN" "$ENVF" lightx2v & CP=$!
  while kill -0 $CP 2> /dev/null; do wait $CP; rc=$?; done
  wait $CP 2> /dev/null; r2=$?; [ $r2 = 127 ] || rc=$r2; CP=
  echo "both1764: arm $a ended rc $rc, $(($(date +%s) - S)) s into the job, load $(cut -d' ' -f1 /proc/loadavg)"
  case $rc in 0|7) ;; *) break ;; esac
done
exit $rc
