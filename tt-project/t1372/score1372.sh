#!/usr/bin/env bash
# score1372.sh (task 1372): VBench rows of part A's raw exports (served Mystic 8+3 and the four full-file Mystic
# arms, seeds 42/43/44), only through harness/bin/fasth3-score --list (4 places on blx04; more than 4 clips go to
# exabox by themselves when its connection is up). Fast dimensions for every clip, motion_smoothness for the served
# arm and the LightX2V 4+3 arms. TT Console's rows are task 1380's logs of the same three clips (not scored again).
# Logs: <result folder>/vb/<clip>.<fast|ms>.log, each with one `VB {json}` line.
# Launch: ttp detach t1372score --idle-ok "waits on scoring places" -- bash score1372.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/bg-kept/t1372/mystic
FAST=subject_consistency,background_consistency,imaging_quality
mkdir -p $R/vb
: > $R/vb/list.tmp
for s in 42 43 44; do
  for a in v1tm025-ex4s-10-f8-2p v1nm025lx-ex4s-10-f4-2p v1nm025lx-ex4s-10-f4-2m v1nm025lx-ex4s-10-f4-eu v1nm025hf-ex4s-10-f8-eu; do
    c=$R/clips/$a-s$s.mp4; [ -s $c ] && echo "$c $a-s$s $FAST $R/vb/$a-s$s.fast.log" >> $R/vb/list.tmp
  done
done
for s in 42 43 44; do for a in v1tm025-ex4s-10-f8-2p v1nm025lx-ex4s-10-f4-2p v1nm025lx-ex4s-10-f4-2m; do
  c=$R/clips/$a-s$s.mp4; [ -s $c ] && echo "$c $a-s$s motion_smoothness $R/vb/$a-s$s.ms.log" >> $R/vb/list.tmp
done; done
mv $R/vb/list.tmp $R/vb/list.txt
echo "SCORE1372: $(wc -l < $R/vb/list.txt) rows, $(TZ=America/Los_Angeles date '+%H:%M PST')"
$P/harness/bin/fasth3-score --list $R/vb/list.txt; rc=$?
echo "SCORE1372: done rc $rc, $(grep -l 'VB {' $R/vb/*.log 2>/dev/null | wc -l) logs with a VB line, $(TZ=America/Los_Angeles date '+%H:%M PST')"
touch $R/vb/score.done
exit $rc
