#!/bin/bash
# t1725, third chain on yyz2-d30u08 (12-13): the served-order job once more with a fourth clip, a5-s42, the worker's
# second new soundtrack (what a served worker repeats after its first request with sound), both arms at each tree's
# default. Starts after the second chain's DONE (one job of ours at a time), results in box4. Nothing is pushed.
#   chain3-1725.sh <base commit 12 hex> <head commit 12 hex> <the second chain's rc file>
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; X=$P/worktrees/t1725/tt-project/t1725; L2=/home/smarton/fasth3/data/t1725/box2
export T1725_BASE=${1:?base} T1725_HEAD=${2:?head} T1725_L=/home/smarton/fasth3/data/t1725/box4 T1725_SFX=wdef
RC2=${3:?rc file of the second chain}
export KEEPTXT="keep_audio_encoder at each tree's default; a fourth clip, a5-s42, is the worker's second new soundtrack"
mkdir -p $T1725_L/jobs $T1725_L/pair $T1725_L/case/head
T0=$(date +%s)
while [ ! -e $L2/DONE ] && [ ! -e $L2/FAIL ] && [ ! -e $RC2 ] && [ $(($(date +%s) - T0)) -lt 10800 ]; do sleep 30; done
[ -e $L2/DONE ] || { echo "the second chain did not end with DONE: $(cat $L2/FAIL 2> /dev/null | cut -c1-300)" > $T1725_L/FAIL; exit 0; }
if [ ! -e $T1725_L/STAGED ]; then
  bash $X/stage1725.sh $T1725_BASE $T1725_HEAD > $T1725_L/jobs/stage.log 2>&1 || { echo "stage: $(tail -n 2 $T1725_L/jobs/stage.log | tr '\n' ' ')" > $T1725_L/FAIL; exit 0; }
  cp $L2/t1709-cuta.jsonl $L2/QUADREPLY $T1725_L/ 2> /dev/null
  cp $L2/pair/rows1725-head.md $T1725_L/pair/; cp $L2/case/head/rows.txt $T1725_L/case/head/ 2> /dev/null
  touch $T1725_L/pair.ok $T1725_L/case.ok
  tail -n 4 $T1725_L/jobs/stage.log > $T1725_L/STAGED
fi
exec bash $X/chainbox1725.sh
