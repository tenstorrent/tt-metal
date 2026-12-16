#!/bin/bash
# Task 1946: put the served tree (54bc1bd94258), the 12-13 tree (a03c58046a92) and the 12-13 build (7521c0d87053, delta over build-a29b7b89691c) on yyz2-c21u08.
set -e
B=/mnt/raid/smarton/fasth3-c21u08; D=/home/smarton/fasth3/data
R="rsync -a --partial --bwlimit=2000 -e 'ssh -o BatchMode=yes' --exclude .git"
for t in 54bc1bd94258 a03c58046a92; do
  nice -n 19 ttp copy -- rsync -a --partial --bwlimit=2000 -e "ssh -o BatchMode=yes" --exclude '.git' $D/t1946/tree-$t/ yyz2-c21u08:$B/tree-$t/
  echo "TREE $t done"
done
ssh -o BatchMode=yes yyz2-c21u08 "[ -e $B/build-7521c0d87053 ] || nice -n 19 cp -al $B/build-a29b7b89691c $B/build-7521c0d87053"
nice -n 19 ttp copy -- rsync -a --partial --bwlimit=2000 -e "ssh -o BatchMode=yes" --exclude '.git' $D/builds/7521c0d87053/ yyz2-c21u08:$B/build-7521c0d87053/
echo STAGE_DONE
