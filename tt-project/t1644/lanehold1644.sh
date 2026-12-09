#!/bin/bash
# Task 1644 (modelled on t1622/lanehold1622.sh): ONE hold of the lane for one cell, run under `ttp lock <lane>`:
# the ON job (as served), then the OFF job (MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load), each one model load with a
# warm-up clip and the seed-42 and seed-43 clips from the same start noise. Both arms on one box in one hold.
#   lanehold1644.sh <cell> <frames> [budget of the ON job, s]
# Exits 0 both arms have both clips, 7 time ran out (send again: finished clips are skipped), else the job's code.
# The hold stays under 600 s: the OFF job gets what is left of 570 s.
set -u
L=${LANE1644_BOX:-yyz2-c21u08}; T=${LANE1644_DIR:-/mnt/raid/smarton/fasth3-c21u08}
S="ssh -n -o BatchMode=yes -o ConnectTimeout=15"
CELL=${1:?cell}; N=${2:?frames}; B1=${3:-300}
SIZE=${CELL#*-}; A=ex4s-z$SIZE-n$N-f6-e-s42; B=ex4s-z$SIZE-n$N-f6-e-s43
PLAN=w$A,$A,$B; ON=flashon-t1644-$CELL; OFF=flashoff-t1644-$CELL
t0=$(date +%s); tag=$(date -u +%H%M%S)
have() { $S $L "test -s $T/out/$1/$1-$A.json && test -s $T/out/$1/$1-$A.mp4 && test -s $T/out/$1/$1-$B.json && test -s $T/out/$1/$1-$B.mp4"; }
rcon=0
if ! have $ON; then $S $L $T/bin/job1644.sh flash t1644-on-$tag $B1 $ON $PLAN t1644-on.env; rcon=$?; fi
case $rcon in 0|7) ;; *) exit $rcon ;; esac
left=$((570 - ($(date +%s) - t0))); rcoff=7
if have $OFF; then rcoff=0
elif [ $left -ge 160 ]; then $S $L $T/bin/job1644.sh flash t1644-off-$tag $left $OFF $PLAN t1644-off.env; rcoff=$?; fi
[ $rcon = 0 ] && [ $rcoff = 0 ] && exit 0
case $rcoff in 0|7) exit 7 ;; *) exit $rcoff ;; esac
