#!/bin/bash
# lanehold1622.sh <clip token> <cell> [<seconds for the ON arm>]: one hold of lane yyz2-c21u08 for one seed-44 first +
# last pair of task 1622: the ON arm (the lane job's Flash settings, table floor on) and then the OFF arm
# (MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load) with what is left of 570 s. Same box, same build (build-a29b7b89691c, tree
# b3c81d4fdda5), same start noise (seed 44).
# Run only as: ttp lock yyz2-c21u08 -- bash tt-project/t1622/lanehold1622.sh <token> <cell>
# An arm whose clip is kept is skipped. Exit 0 both kept; 7 send again; else the job's own code (75 busy, 4, 6, 3, 2).
set -u
L=${LANE1622_BOX:-yyz2-c21u08}; T=${LANE1622_DIR:-/mnt/raid/smarton/fasth3-c21u08}
S="ssh -n -o BatchMode=yes -o ConnectTimeout=15"
TOK=${1:?clip token}; CELL=${2:?cell}; B1=${3:-300}
PLAN=w$TOK,$TOK; ON=flashon-t1622-$CELL; OFF=flashoff-t1622-$CELL
t0=$(date +%s); tag=$(date -u +%H%M%S)
have() { $S $L "test -s $T/out/$1/$1-$TOK.json && test -s $T/out/$1/$1-$TOK.mp4"; }
rcon=0
if ! have $ON; then $S $L $T/bin/job1622.sh flash t1622-on-$tag $B1 $ON $PLAN t1622-on.env; rcon=$?; fi
echo "lanehold1622: $CELL ON rc $rcon after $(($(date +%s) - t0)) s"
case $rcon in 0|7) ;; *) exit $rcon ;; esac
left=$((570 - ($(date +%s) - t0))); rcoff=7
if have $OFF; then rcoff=0
elif [ $left -ge 160 ]; then $S $L $T/bin/job1622.sh flash t1622-off-$tag $left $OFF $PLAN t1622-off.env; rcoff=$?; fi
echo "lanehold1622: $CELL OFF rc $rcoff, hold $(($(date +%s) - t0)) s"
[ $rcon = 0 ] && [ $rcoff = 0 ] && exit 0
case $rcoff in 0|7) exit 7 ;; *) exit $rcoff ;; esac
