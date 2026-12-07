#!/usr/bin/env bash
# score1445.sh (task 1445): VBench rows of the 10 s Flash clips' raw exports and of the served 8-step HyperFlow clips
# from the same requests, only through harness/bin/fasth3-score --list (4 places on blx04; more than 4 clips go to
# exabox by themselves). Fast dimensions and motion_smoothness, rows of their own. The 4 s clips are left out (under
# the authors' floor of 124 frames). A rerun scores only what is new. Logs: <post>/vb/<clip>.<fast|ms>.log, each with
# one `VB {json}` line. One run at a time (flock).
#   ttp detach score1445 --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t1445/score1445.sh
set -u
# Order o591 (14:49 PST 12-07): no VBench scoring starts on blx04. `fasth3-score --list` sends a long list to exabox,
# but while that Slurm job waits in its queue the driver scores the list's clips on blx04, one at a time, and no switch
# turns that off: run 5297's list (exabox job 262544, never started) put 12 rows on blx04 that way. So this script runs
# only with T1445_SCORE_OFFBOX=1, set by a run that has checked one of: fasth3-score has a route that keeps a list off
# blx04 (the Beanfield route, once task 1461 posts `ROWS scoring route beanfield`), or the list's exabox job has
# started or ended (then no row is scored here; a row claimed `local` and never scored is left without a score).
[ "${T1445_SCORE_OFFBOX:-0}" = 1 ] || { echo "SCORE1445: refused: no VBench scoring starts on blx04 (order o591); see this script's head"; exit 2; }
P=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/data/t1445/post
S=/home/smarton/fasth3/data/t1429/post/clips
FAST=subject_consistency,background_consistency,imaging_quality
SERVED="$S/hffe5-ex4s-n243-S-e-s44-raw.mp4 $S/hffs1-ex4s-n243-S-e-s42-raw.mp4 $S/hffs1-ex4s-n243-S-e-s43-raw.mp4 $S/hffs1-ex4s-n243-S-a-s44-raw.mp4 $S/hffm1-mos-n243-S-t-s44-raw.mp4"
mkdir -p $R/vb
exec 9> $R/vb/lock; flock 9
: > $R/vb/list.tmp
for d in "$FAST fast" "motion_smoothness ms"; do
  set -- $d
  for c in $R/clips/flash*-n243-*-raw.mp4 $SERVED; do
    [ -s "$c" ] || continue; n=$(basename "$c" -raw.mp4)
    case $n in flash?-w*) continue ;; esac
    echo "$c $n $1 $R/vb/$n.$2.log" >> $R/vb/list.tmp
  done
done
mv $R/vb/list.tmp $R/vb/list.txt
echo "SCORE1445: $(wc -l < $R/vb/list.txt) rows, $(TZ=America/Los_Angeles date '+%H:%M PST')"
$P/harness/bin/fasth3-score --list $R/vb/list.txt; rc=$?
echo "SCORE1445: done rc $rc, $(grep -l '^VB ' $R/vb/*.log 2>/dev/null | wc -l) logs with a VB line, $(TZ=America/Los_Angeles date '+%H:%M PST')"
exit $rc
