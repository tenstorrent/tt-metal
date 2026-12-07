#!/usr/bin/env bash
# score1422.sh (task 1422): VBench rows of the raw exports post1422.sh made, only through harness/bin/fasth3-score
# --list (4 places on blx04; more than 4 clips go to exabox by themselves). Fast dimensions for every 10 s hedgehog
# clip of every arm, motion_smoothness for the arms the pass lines read (F, S, 5, 50). A rerun scores only what is
# new. Logs: <results>/vb/<clip>.<fast|ms>.log, each with one `VB {json}` line. One run at a time (flock).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
R=${T1422_R:-/home/smarton/fasth3/private/fast-vs-full}
FAST=subject_consistency,background_consistency,imaging_quality
mkdir -p $R/vb
exec 9> $R/vb/lock; flock 9
: > $R/vb/list.tmp
for c in $R/clips/*-ex4fl-10-*-raw.mp4; do
  [ -s "$c" ] || continue; n=$(basename "$c" -raw.mp4)
  echo "$c $n $FAST $R/vb/$n.fast.log" >> $R/vb/list.tmp
done
for c in $R/clips/srv-ex4fl-10-*-raw.mp4 $R/clips/v1n-ex4fl-10-*-raw.mp4; do
  [ -s "$c" ] || continue; n=$(basename "$c" -raw.mp4)
  echo "$c $n motion_smoothness $R/vb/$n.ms.log" >> $R/vb/list.tmp
done
mv $R/vb/list.tmp $R/vb/list.txt
echo "SCORE1422: $(wc -l < $R/vb/list.txt) rows, $(TZ=America/Los_Angeles date '+%H:%M PST')"
$P/harness/bin/fasth3-score --list $R/vb/list.txt; rc=$?
echo "SCORE1422: done rc $rc, $(grep -l '^VB ' $R/vb/*.log 2>/dev/null | wc -l) logs with a VB line, $(TZ=America/Los_Angeles date '+%H:%M PST')"
exit $rc
