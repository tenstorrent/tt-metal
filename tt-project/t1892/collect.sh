#!/bin/bash
# Task 1892: after chain1892.sh: the rows of each side from yyz2-d30u08 (read only there), then the acceptance script
# of task 1886 with its unchanged rule. Sides with no rows are left out and named. Safe to run again.
set -u
cd /home/smarton/fasth3/tt-metal
BOX=yyz2-d30u08 Q=/mnt/raid/smarton/fasth3-d30u08/t1886 D=/home/smarton/fasth3/data/t1886/edge
mkdir -p $D
args=
for s in edge0a:1 edge0b:1 edge:8 edges:8; do
  side=${s%%:*}
  mkdir -p $D/$side
  timeout 600 rsync -t -e "ssh -o BatchMode=yes -o ConnectTimeout=15" \
    $BOX:$Q/out/$side/ref/par.jsonl $BOX:$Q/out/$side/ref/par.pt $D/$side/ || { echo "collect: $side not copied"; continue; }
  args="$args $s"
done
[ -n "$args" ] || { echo "collect: no side copied"; exit 1; }
tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1886/accept1886.py $D $args > $D/accept.txt 2>&1
echo "collect: accept rc $? sides$args"
tail -n 1 $D/accept.txt
