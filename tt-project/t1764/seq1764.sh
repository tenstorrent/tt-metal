#!/bin/bash
# task 1764: several arm:plan items in ONE device job on the lane, one process an item, back to back (both1764.sh with a
# plan per item). Why: the driver cannot change the clip length inside one process: the audio decoder's trace of the
# first length is live and the second length raises "audio CCL is not prepared for this decoder/shape" (job t1764-ab-v13,
# 08:40 PST 12-13, after its three 10 s clips). So each length gets a process of its own.
#   seq1764.sh <tag> <env file under t1757/tasks> <total s, at most 570> <arm:plan> [<arm:plan> ...]    arm = v12 or v13
# An item that ends 0 or 7 lets the next start while 150 s or more are left. Exit: the last item's code; 7 when an item
# did not start or one stopped on time (send the job again: the clips done stay and a done item opens nothing).
set -u
TAG=${1:?tag}; ENVF=${2:?env file}; TOTAL=${3:?total s}; shift 3
case $TOTAL in ''|*[!0-9]*) echo "seq1764: total is seconds"; exit 2 ;; esac
[ $TOTAL -le 570 ] || { echo "seq1764: at most 570 s"; exit 2; }
[ $# -ge 1 ] || { echo "seq1764: no item"; exit 2; }
D=$(cd "$(dirname "$0")" && pwd); S=$(date +%s); CP=; rc=7; i=0; any7=0
trap '[ -z "$CP" ] || kill -TERM $CP 2> /dev/null' TERM HUP INT
for it in "$@"; do
  a=${it%%:*}; plan=${it#*:}; i=$((i + 1))
  case $a in v12|v13) ;; *) echo "seq1764: arm v12 or v13"; exit 2 ;; esac
  left=$((TOTAL - ($(date +%s) - S)))
  if [ $left -lt 150 ]; then echo "seq1764: $left s left, item $i ($it) not started (send the job again)"; rc=7; break; fi
  $D/job1764.sh flash $TAG-$i-$a $left t1764$a-served "$plan" "$ENVF" lightx2v & CP=$!
  while kill -0 $CP 2> /dev/null; do wait $CP; rc=$?; done
  wait $CP 2> /dev/null; r2=$?; [ $r2 = 127 ] || rc=$r2; CP=
  echo "seq1764: item $i ($a, $plan) ended rc $rc, $(($(date +%s) - S)) s into the job, load $(cut -d' ' -f1 /proc/loadavg)"
  case $rc in 0) ;; 7) any7=1 ;; *) break ;; esac
done
[ $rc = 0 ] && [ $any7 = 1 ] && rc=7
exit $rc
