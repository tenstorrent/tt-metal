#!/bin/bash
# Task 1644, the nine-seed look (RULE-fl10-768x1344-wide.txt): ONE hold of the lane, run under `ttp lock <lane>`:
# Flash first + last 10 s 768x1344, the ON job (as served, rung 77824), then the OFF job (MINIMAX_H3_AGMM_TABLE_FLOOR=0
# at load, rung 82688), each one model load with a warm-up clip and the clips of seeds 45-50 from the same start noise.
#   lanehold1644w.sh [budget of the ON job, s]
# Exits 0 both arms have every clip, 7 time ran out (send again: finished clips are skipped), else the job's code.
# The hold stays under 600 s: the OFF job gets what is left of 570 s.
set -u
L=${LANE1644_BOX:-yyz2-c21u08}; T=${LANE1644_DIR:-/mnt/raid/smarton/fasth3-c21u08}
S="ssh -n -o BatchMode=yes -o ConnectTimeout=15"
CELL=fl10-768x1344; N=243; SIZE=768x1344; SEEDS=${WIDE1644_SEEDS:-45 46 47 48 49 50}; B1=${1:-320}
tok() { echo ex4s-z$SIZE-n$N-f6-e-s$1; }
PLAN=w$(tok ${SEEDS%% *}); for s in $SEEDS; do PLAN=$PLAN,$(tok $s); done
ON=flashon-t1644-$CELL; OFF=flashoff-t1644-$CELL
t0=$(date +%s); tag=w$(date -u +%H%M%S)
have() { local c=true s; for s in $SEEDS; do c="$c && test -s $T/out/$1/$1-$(tok $s).json && test -s $T/out/$1/$1-$(tok $s).mp4"; done; $S $L "$c"; }
rcon=0
if ! have $ON; then $S $L $T/bin/job1644.sh flash t1644-on-$tag $B1 $ON $PLAN t1644-on.env; rcon=$?; fi
case $rcon in 0|7) ;; *) exit $rcon ;; esac
left=$((570 - ($(date +%s) - t0))); rcoff=7
if have $OFF; then rcoff=0
elif [ $left -ge 160 ]; then $S $L $T/bin/job1644.sh flash t1644-off-$tag $left $OFF $PLAN t1644-off.env; rcoff=$?; fi
[ $rcon = 0 ] && [ $rcoff = 0 ] && exit 0
case $rcoff in 0|7) exit 7 ;; *) exit $rcoff ;; esac
