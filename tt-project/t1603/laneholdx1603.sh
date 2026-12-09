#!/bin/bash
# laneholdx1603.sh: one hold of lane yyz2-c21u08 for seeds 42 and 43 of the 10 s 1536x672 text pair (seed 44:
# laneholdw1603.sh): the ON arm (rung 73728, default) and then the OFF arm (MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load,
# rung 76800) with what is left of 570 s. One warm-up clip and the two row clips per arm.
# Run only as: ttp lock yyz2-c21u08 -- bash tt-project/t1603/laneholdx1603.sh
# An arm whose clips are kept is skipped. Exit 0 both kept; 7 send again; else the job's own code (75 busy, 4, 6, 3).
set -u
L=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; S="ssh -n -o BatchMode=yes -o ConnectTimeout=15"
A=mos-z1536x672-n243-f6-t-s42; B=mos-z1536x672-n243-f6-t-s43; PLAN=w$A,$A,$B; ON=flashon-t1603-x10; OFF=flashoff-t1603-x10
t0=$(date +%s); tag=$(date -u +%H%M%S)
have() { $S $L "test -s $T/out/$1/$1-$A.json && test -s $T/out/$1/$1-$A.mp4 && test -s $T/out/$1/$1-$B.json && test -s $T/out/$1/$1-$B.mp4"; }
rcon=0
if ! have $ON; then $S $L $T/bin/job1603.sh flash t1603-on-$tag ${LANE1603_B1:-300} $ON $PLAN t1603-on.env; rcon=$?; fi
echo "laneholdx1603: ON rc $rcon after $(($(date +%s) - t0)) s"
case $rcon in 0|7) ;; *) exit $rcon ;; esac
left=$((570 - ($(date +%s) - t0))); rcoff=7
if have $OFF; then rcoff=0
elif [ $left -ge 200 ]; then $S $L $T/bin/job1603.sh flash t1603-off-$tag $left $OFF $PLAN t1603-off.env; rcoff=$?; fi
echo "laneholdx1603: OFF rc $rcoff, hold $(($(date +%s) - t0)) s"
[ $rcon = 0 ] && [ $rcoff = 0 ] && exit 0
case $rcoff in 0|7) exit 7 ;; *) exit $rcoff ;; esac
