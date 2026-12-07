#!/usr/bin/env bash
# score1442.sh (task 1442): VBench rows of the adapter arms' raw exports, only through harness/bin/fasth3-score --list
# (4 places on blx04; more than 4 clips go to exabox by themselves). Fast dimensions and motion_smoothness for every
# clip of arms L, Lo and H; the rows of S and of the 49-forward clips are task 1422's
# (/home/smarton/fasth3/private/fast-vs-full/vb). A rerun scores only what is new. Logs:
# <results>/vb/<clip>.<fast|ms>.log, each with one `VB {json}` line. One run at a time (flock).
#   ttp detach score1442 --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t1442/score1442.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/eros-adapters
FAST=subject_consistency,background_consistency,imaging_quality
mkdir -p $R/vb
exec 9> $R/vb/lock; flock 9
: > $R/vb/list.tmp
for c in $R/clips/L-ex4fl-10-*-raw.mp4 $R/clips/Lo-ex4fl-10-*-raw.mp4 $R/clips/H-ex4fl-10-*-raw.mp4; do
  [ -s "$c" ] || continue; n=$(basename "$c" -raw.mp4)
  case $n in *-w) continue ;; esac
  echo "$c $n $FAST $R/vb/$n.fast.log" >> $R/vb/list.tmp
done
for c in $R/clips/L-ex4fl-10-*-raw.mp4 $R/clips/Lo-ex4fl-10-*-raw.mp4 $R/clips/H-ex4fl-10-*-raw.mp4; do
  [ -s "$c" ] || continue; n=$(basename "$c" -raw.mp4)
  case $n in *-w) continue ;; esac
  echo "$c $n motion_smoothness $R/vb/$n.ms.log" >> $R/vb/list.tmp
done
mv $R/vb/list.tmp $R/vb/list.txt
echo "SCORE1442: $(wc -l < $R/vb/list.txt) rows, $(TZ=America/Los_Angeles date '+%H:%M PST')"
$P/harness/bin/fasth3-score --list $R/vb/list.txt; rc=$?
echo "SCORE1442: done rc $rc, $(grep -l '^VB ' $R/vb/*.log 2>/dev/null | wc -l) logs with a VB line, $(TZ=America/Los_Angeles date '+%H:%M PST')"
exit $rc
