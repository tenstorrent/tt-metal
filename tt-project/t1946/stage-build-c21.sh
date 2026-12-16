#!/bin/bash
# Task 1946: put build 91b739f8f40b (blx04 data/builds) on yyz2-c21u08 as a delta over its build-a29b7b89691c (hard-linked copy first).
set -e
B=/mnt/raid/smarton/fasth3-c21u08
ssh -o BatchMode=yes yyz2-c21u08 "[ -e $B/build-91b739f8f40b ] || nice -n 19 cp -al $B/build-a29b7b89691c $B/build-91b739f8f40b"
nice -n 19 ttp copy -- rsync -a --partial --bwlimit=2000 -e "ssh -o BatchMode=yes" --exclude '.git' /home/smarton/fasth3/data/builds/91b739f8f40b/ yyz2-c21u08:$B/build-91b739f8f40b/
echo STAGE_DONE
