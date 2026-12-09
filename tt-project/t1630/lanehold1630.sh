#!/bin/bash
# lanehold1630.sh (copy of t1603/laneholdx1603.sh): one hold of lane yyz2-c21u08 for scene sc1 (still textured
# background), text 10 s 1536x672, seeds 42, 43, 44: the ON arm (rung 73728, default) and then the OFF arm
# (MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load, rung 76800) with what is left of 570 s. One warm-up clip and the three row
# clips per arm. Uses task 1603's lane files as they are (bin/job1603.sh, tasks/t1603-{on,off}.env, tree 6922546cce57).
# Run only as: ttp lock yyz2-c21u08 -- bash tt-project/t1630/lanehold1630.sh
# An arm whose clips are kept is skipped. Exit 0 both kept; 7 send again; else the job's own code (75 busy, 4, 6, 3).
set -u
L=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; S="ssh -n -o BatchMode=yes -o ConnectTimeout=15"
P=sc1s-z1536x672-n243-f6-t-s; PLAN=w${P}42,${P}42,${P}43,${P}44; ON=flashon-t1630-sc1; OFF=flashoff-t1630-sc1
t0=$(date +%s); tag=$(date -u +%H%M%S)
have() { $S $L "for s in 42 43 44; do test -s $T/out/$1/$1-$P\$s.json && test -s $T/out/$1/$1-$P\$s.mp4 || exit 1; done"; }
rcon=0
if ! have $ON; then $S $L $T/bin/job1603.sh flash t1630-on-$tag ${LANE1630_B1:-300} $ON $PLAN t1603-on.env; rcon=$?; fi
echo "lanehold1630: ON rc $rcon after $(($(date +%s) - t0)) s"
case $rcon in 0|7) ;; *) exit $rcon ;; esac
left=$((570 - ($(date +%s) - t0))); rcoff=7
if have $OFF; then rcoff=0
elif [ $left -ge 200 ]; then $S $L $T/bin/job1603.sh flash t1630-off-$tag $left $OFF $PLAN t1603-off.env; rcoff=$?; fi
echo "lanehold1630: OFF rc $rcoff, hold $(($(date +%s) - t0)) s"
[ $rcon = 0 ] && [ $rcoff = 0 ] && exit 0
case $rcoff in 0|7) exit 7 ;; *) exit $rcoff ;; esac
