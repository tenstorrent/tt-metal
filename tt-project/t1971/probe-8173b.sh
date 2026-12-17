#!/bin/bash
# Task 1971, run 8173's wait (after the update of 17:02 PST 12-16): exit 0 once there is something to read:
# the chain t1971-c21z has ended, a 10 s picker cell's sound rows are posted with no VERDICT read yet, or a job has
# all its cells done and is not read. Read-only; prints one fixed line while not yet.
cd /home/smarton/fasth3/tt-metal || exit 2
D=/home/smarton/fasth3/data/t1971
[ -s tt-project/state/runs/8173/t1971-c21z.rc ] && { echo "t1971: the chain has ended"; exit 0; }
for c in st10p4s tx10p4s; do
  grep -q "^$c	" $D/posted-8173.txt 2> /dev/null && [ ! -e $D/verdict-$c.read ] && { echo "t1971: rows of $c are posted, its VERDICT line is owed"; exit 0; }
done
for j in j19 j20 j21; do
  grep -q "^[0-9:]* PST $j: all cells done" $D/c21.state 2> /dev/null && [ ! -e $D/c21-$j.read ] && { echo "t1971: $j has all its cells"; exit 0; }
done
echo "t1971: waiting for the lane jobs j19, j20 and j21 on yyz2-c21u08"
exit 1
