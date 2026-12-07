#!/bin/bash
# Task 1417 (blx04): copy guard1417.sh, bfenc1417.sh and bfadd1417.sh to a Beanfield box and run bfadd1417.sh there. usage: bfaddpush1417.sh BOX
set -u
b=${1:?BOX}; T=/home/smarton/fasth3/tt-metal/tt-project/t1417; S="ssh -o BatchMode=yes -o ConnectTimeout=15"
for n in 1 2 3; do
  timeout 240 rsync -a -e "$S" $T/guard1417.sh $T/bfenc1417.sh $T/bfadd1417.sh "$b":/home/smarton/fasth3-ref1417/code/ < /dev/null && break
  echo "copy try $n failed"; [ $n = 3 ] && exit 1; sleep 20
done
echo "copied $(date -u +%T)Z"
timeout 420 $S "$b" bash /home/smarton/fasth3-ref1417/code/bfadd1417.sh < /dev/null
echo "bfadd rc $? $(date -u +%T)Z"
