#!/bin/bash
# vbman1756.sh: the man's VBench rows on the scoring route's fallback host yyz2-c21u08 (load 4 on 64 CPUs at 05:15 PST
# 12-13, parity passed, `fasth3-score-bean up` says usable), beside the woman's list that after1756.sh scores on
# yyz2-c31u02 under a CPU reference render (load 47): 8 processes a host, so both lists end near 06:00 PST, not 06:40.
# Waits for redo1756.sh to bring the man's clips, scores a list of its own (same log files as list-man.txt: the
# scorer locks a line's log, so redo1756.sh's later call scores no line twice), waits for REDO END, then builds the
# table of both pictures again. Lines go to $D/after.log.
D=/home/smarton/fasth3/data/voice-cardfile; W=/home/smarton/fasth3/tt-metal; S=$W/tt-project/t1756
L=$D/vbench/list-man-c21.txt
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') vbman: $*" | tee -a $D/after.log; }
t=0; while ! grep -q ' redo: clips man rc ' $D/after.log && [ $t -lt 2400 ]; do sleep 15; t=$((t + 15)); done
: > $L
for F in v1t card; do
  for c in $D/out/man-$F/clips/*.mp4; do
    [ -e "$c" ] || continue; b=$(basename $c .mp4)
    echo "$c t1756-man-$F-$b imaging_quality,motion_smoothness $D/vbench/man-$F-$b.log" >> $L
  done
done
say "list man for yyz2-c21u08: $(wc -l < $L) clips (waited $t s)"
src=75; i=0
while [ $src != 0 ] && [ $i -lt 3 ]; do   # 75: the host not usable right now, or lines left; a rerun resumes
  FASTH3_SCORE_BEAN_HOST=yyz2-c21u08 $W/tt-project/harness/bin/fasth3-score --bean --list $L >> $D/vbench/score-man.out 2>&1; src=$?
  i=$((i + 1)); [ $src = 0 ] || sleep 60
done
say "score man on yyz2-c21u08 rc $src: $(cat $D/vbench/man-*.log 2> /dev/null | grep -c '^VB ') VB rows"
t=0; while ! grep -q ' REDO END' $D/after.log && [ $t -lt 5400 ]; do sleep 20; t=$((t + 20)); done
python3 $S/table1756.py $D man woman --json $D/verdict.json > $D/table-all.md 2>&1; trc=$?
say "VBMAN END src=$src table rc $trc (waited $t s for the redo step), VB rows man $(cat $D/vbench/man-*.log 2> /dev/null | grep -c '^VB ') woman $(cat $D/vbench/woman-*.log 2> /dev/null | grep -c '^VB ')"
[ $trc = 0 ]
