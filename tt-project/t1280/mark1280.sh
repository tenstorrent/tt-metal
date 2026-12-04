#!/bin/bash
# mark1280.sh: the 2 h progress mark of order entry o379 while task #1280 waits on its VBench lists (E11 of
# RULE-EULER.txt and the 8+3 pair's VBench row). One 'progress:' note and the obligation's progress record, both
# with the wait probe's own line. No device, no scoring, nothing started or stopped. Prints the next mark's epoch.
G=/home/smarton/fasth3/tt-metal
line=$(bash $G/tt-project/t1280/vbwait1280.sh 2>&1 | tail -n 1 | cut -c1-200)
now=$(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')
txt="progress: task #1280 at $now: both arm S scenes are read (ex4 MISS, ex2 MISS by RULE-EULER.txt: no stream pick, no note to sulphur) and the 8+3 pair is a MISS; only the VBench rows are open. $line. Next: the tables with the VBench rows, then the final hand-off."
$G/tt-project/harness/bin/ttp note "$txt" 2>&1 | tail -n 2 | cut -c1-200
$G/tt-project/harness/bin/ttp obligation progress o379 "$txt" 2>&1 | tail -n 2 | cut -c1-200
echo "next mark epoch: $(( $(date +%s) + 6600 ))"
