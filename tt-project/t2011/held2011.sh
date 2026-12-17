#!/bin/bash
# held2011.sh <seed> <arm> ...: the reads of one held-out seed after its masks are frozen (rows, pair clips, stills,
# blind pairs). The masks of the seed must exist (analyze2011.py refuses otherwise).
set -u
cd /home/smarton/fasth3/tt-metal
seed=$1; shift
A="tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t2011/analyze2011.py"
$A rows "$seed" "$@" 2>&1 | tail -40
for arm in "$@"; do
  case $arm in
    N) lab="sparse forwards 3-6, blocks 0, 1, 47, 48 dense, seed $seed";;
    NE) lab="sparse forwards 3-4, blocks 0, 1, 47, 48 dense, seed $seed";;
    M234) lab="sparse forwards 2-4, all blocks, seed $seed";;
    *) lab="$arm, seed $seed";;
  esac
  $A side "$seed" "$arm" "$lab" 2>&1 | tail -1
  $A stills "$seed" "$arm" 0 120 242 2>&1 | tail -1
  $A blind "$seed" "$arm" 2>&1 | tail -1
done
