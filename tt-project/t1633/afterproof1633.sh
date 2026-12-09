#!/bin/bash
# afterproof1633.sh <rc file of the detached proof job>: waits (detached, never a worker) for the landing proof job
# of task 1633 to end, writes the frames-hash check to $D/post/PROOF-land.txt and, on PROOF pass, runs
# canvaschain1633.sh (the seed-44 pairs of the two other canvases).
set -u
H=$(cd "$(dirname "$0")" && pwd); D=/home/smarton/fasth3/data/t1633; rcf=$1
for i in $(seq 90); do [ -e "$rcf" ] && break; sleep 10; done
[ -e "$rcf" ] || { echo "AFTER_END the proof job did not end in 15 min"; exit 6; }
python3 -I $H/check1633land.py $D/out fl1633l-ex4s-n243-f6-e-s44=1130b80fcce284ad \
  fl1633l-mos-n243-f6-t-s44=c126f1c4565da800 fl1633lo-ex4s-n243-f6-e-s44=2d24fdb520f8f854 > $D/post/PROOF-land.txt 2>&1
cat $D/post/PROOF-land.txt
grep -q '^PROOF pass' $D/post/PROOF-land.txt || { echo "AFTER_END proof not passed: no canvas job"; exit 5; }
exec bash $H/canvaschain1633.sh
