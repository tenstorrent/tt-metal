#!/bin/bash
# Task 2033: read arm <arm> of job <job> with task 2019's readers (first stage), score it on the device backend, read again.
#   chain2033.sh <job> <arm>
# Arm A's VBench logs are task 2019's (A repeats bit for bit: its sound hash matched in job 1).
set -u
ROOT=/home/smarton/fasth3/tt-metal
K=$ROOT/tt-project/worktrees/t2019/tt-project/t2019
export T2019_DATA=/home/smarton/fasth3/data/t2033
export T2019_LOOK=/home/smarton/fasth3/private/t2019-hyperflow-matmul
D=$T2019_DATA job=$1 arm=$2
mkdir -p $D/score $D/chain
bash $K/post2019.sh --first $arm > $D/chain/first-$arm.log 2>&1
echo "$(date '+%H:%M') first stage of $arm: exit $?"
: > $D/score/list-$arm.txt
for a in A $arm; do
    j=$job; [ $a = A ] && j=j1
    for f in $D/out/$j/$a/clip-$a-*.mp4; do
        t=$(basename $f .mp4); t=${t#clip-}
        echo "$f t2019-$t - $D/score/$t.log" >> $D/score/list-$arm.txt
    done
done
$ROOT/tt-project/harness/bin/fasth3-score --device --list $D/score/list-$arm.txt > $D/chain/score-$arm.log 2>&1
echo "$(date '+%H:%M') score $arm: exit $?, rows $(grep -l 'VB {' $D/score/$arm-*.log | wc -l)"
bash $K/post2019.sh $arm > $D/chain/post-$arm.log 2>&1
echo "$(date '+%H:%M') full read of $arm: exit $?"
