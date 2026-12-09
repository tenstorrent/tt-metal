#!/bin/bash
# Task 1644: remove what this task staged and rendered inside the lane folder (nothing outside it). The fitted
# pictures in/frames/ex4-{first,last}-z*.png were there before this task (task 1622's) and stay.
#   undo1644.sh [alias] [lane folder]
set -u
L=${1:-yyz2-c21u08}; T=${2:-/mnt/raid/smarton/fasth3-c21u08}
case $T in */fasth3-*) ;; *) echo "undo1644: $T is not a FastH3 lane folder"; exit 2 ;; esac
ssh -n -o BatchMode=yes -o ConnectTimeout=15 $L "rm -rf $T/out/flashon-t1644-fl1?-* $T/out/flashoff-t1644-fl1?-* && rm -f $T/in/drive_flash1644.py $T/bin/job1644.sh $T/tasks/t1644-on.env $T/tasks/t1644-off.env && ls $T/out | grep -c t1644"
echo "undo1644 rc=$?"
