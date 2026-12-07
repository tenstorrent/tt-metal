#!/bin/bash
# Task 1417, on blx04: copy one of this folder's scripts to a Beanfield box's code folder and run it there.
# Usage: bfrun1417.sh <ssh alias> <script> [args...]. The tunnel drops connections: 3 tries a step, so the
# script must be safe to run twice.
H=$(cd "$(dirname "$0")" && pwd)
box=$1
s=$2
shift 2
B=/home/smarton/fasth3-ref1417
for i in 1 2 3; do
  timeout 120 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=15" "$H/$s" "$box:$B/code/" && break
  [ $i = 3 ] && { echo "the copy of $s to $box failed 3 times"; exit 1; }
  sleep 10
done
for i in 1 2 3; do
  timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=15 "$box" bash "$B/code/$s" "$@" < /dev/null && exit 0
  sleep 10
done
echo "the run of $s on $box failed 3 times"
exit 1
