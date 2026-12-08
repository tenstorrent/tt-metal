#!/usr/bin/env bash
# score1508.sh (task 1508): VBench rows of round 2's raw exports, only through harness/bin/fasth3-score --bean --list
# (the Beanfield scoring host; never exabox, whose lane is withdrawn, never blx04). Fast dimensions for every clip
# first, then motion_smoothness for the two two-pass arms. The rows of S and of the 49-forward clips are task 1422's
# (/home/smarton/fasth3/private/fast-vs-full/vb). A rerun scores only what is new. Logs:
# <results>/vb/<clip>.<fast|ms>.log, each with one `VB {json}` line. One run at a time (flock).
#   ttp detach score1508 --idle-ok "waits on the scoring host" -- bash tt-project/t1508/score1508.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/eros-adapters/round2
FAST=subject_consistency,background_consistency,imaging_quality
mkdir -p $R/vb
exec 9> $R/vb/lock; flock 9
: > $R/vb/list.tmp
for c in $R/clips/2pLs3-*-raw.mp4 $R/clips/2pL3-*-raw.mp4 $R/clips/ML-*-raw.mp4 $R/clips/ML3-*-raw.mp4 $R/clips/L4s-*-raw.mp4; do
  [ -s "$c" ] || continue; n=$(basename "$c" -raw.mp4)
  echo "$c $n $FAST $R/vb/$n.fast.log" >> $R/vb/list.tmp
done
for c in $R/clips/2pLs3-*-raw.mp4 $R/clips/2pL3-*-raw.mp4; do
  [ -s "$c" ] || continue; n=$(basename "$c" -raw.mp4)
  echo "$c $n motion_smoothness $R/vb/$n.ms.log" >> $R/vb/list.tmp
done
mv $R/vb/list.tmp $R/vb/list.txt
echo "SCORE1508: $(wc -l < $R/vb/list.txt) rows, $(TZ=America/Toronto date '+%H:%M EST')"
$P/harness/bin/fasth3-score --bean --list $R/vb/list.txt; rc=$?
echo "SCORE1508: done rc $rc, $(grep -l '^VB ' $R/vb/*.log 2>/dev/null | wc -l) logs with a VB line, $(TZ=America/Toronto date '+%H:%M EST')"
exit $rc
