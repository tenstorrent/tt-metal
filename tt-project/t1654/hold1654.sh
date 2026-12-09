#!/bin/bash
# Task 1654 (modelled on t1644/lanehold1644.sh): ONE hold of lane yyz2-d30u08, run under `ttp lock yyz2-d30u08`.
# Up to four jobs, each one model load with a warm-up clip and the seed-44 clip (ex4, 10 s, first + last, 6 forwards):
#   a-base  768x1344 at the base commit, MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load (task 1644's rung-off arm)
#   a-head  768x1344 at the landing head, default path
#   b-base  1344x768 at the base commit, default path
#   b-head  1344x768 at the landing head, default path
# Exits 0 when all four clips are there, 7 when time ran out (send again: finished arms are skipped), else the job's
# code. The hold stays under 600 s: a job gets what is left of 570 s; a base arm starts only with 300 s or more left
# (so its pair fits the same hold), a head arm with 160 s or more.
set -u
L=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
S="ssh -n -o BatchMode=yes -o ConnectTimeout=15"
t0=$(date +%s); tag=$(date -u +%H%M%S)
for ARM in a-base:768x1344:t1654-base-off.env:300 a-head:768x1344:t1654-head.env:160 \
           b-base:1344x768:t1654-base.env:300 b-head:1344x768:t1654-head.env:160; do
  IFS=: read -r a z e need <<< "$ARM"
  A=t1654-$a; K=ex4s-z$z-n243-f6-e-s44
  $S $L "test -s $T/out/$A/$A-$K.json && test -s $T/out/$A/$A-$K.mp4" && continue
  left=$((570 - ($(date +%s) - t0)))
  [ $left -ge $need ] || exit 7
  $S $L $T/bin/job1654.sh flash t1654-$a-$tag $left $A w$K,$K $e; rc=$?
  [ $rc = 0 ] || exit $rc
done
exit 0
