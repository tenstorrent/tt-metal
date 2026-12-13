#!/bin/bash
# redo1756.sh: what the route drop of 04:44-04:55 PST 12-13 cut, for the missing files only, no model in the loop.
# 1. the man's clips again (fetch1756.sh man clips: rsync takes only what is missing or partial);
# 2. the 8 pairs that had no clip (pairs1756.sh skips the pairs already made);
# 3. once after1756.sh has ended (the woman's scoring done), the man's VBench rows through fasth3-score --list;
# 4. the table of both pictures with the VBench rows, then `REDO END`. Lines go to $D/after.log and $D/redo.log.
D=/home/smarton/fasth3/data/voice-cardfile; W=/home/smarton/fasth3/tt-metal; S=$W/tt-project/t1756
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') redo: $*" | tee -a $D/after.log; }
bash $S/fetch1756.sh man clips >> $D/redo.log 2>&1; frc=$?
n=$(ls $D/out/man-v1t/clips $D/out/man-card/clips | grep -c '\.mp4$'); say "clips man rc $frc, $n of 18 here"
bash $S/pairs1756.sh >> $D/redo.log 2>&1; say "pairs rc $?: $(grep 'PAIRS END' $D/redo.log | tail -n 1)"
: > $D/vbench/list-man.txt
for F in v1t card; do
  for c in $D/out/man-$F/clips/*.mp4; do
    [ -e "$c" ] || continue; b=$(basename $c .mp4)
    echo "$c t1756-man-$F-$b imaging_quality,motion_smoothness $D/vbench/man-$F-$b.log" >> $D/vbench/list-man.txt
  done
done
say "list man: $(wc -l < $D/vbench/list-man.txt) clips"
t=0; while ! grep -q ' AFTER END' $D/after.log && [ $t -lt 3600 ]; do sleep 20; t=$((t + 20)); done
say "after step ended: $(grep -c ' AFTER END' $D/after.log) (waited $t s)"
src=75; i=0
while [ $src != 0 ] && [ $i -lt 4 ]; do   # 75: no scoring host usable right now; a rerun resumes
  $W/tt-project/harness/bin/fasth3-score --list $D/vbench/list-man.txt >> $D/vbench/score-man.out 2>&1; src=$?
  i=$((i + 1)); [ $src = 0 ] || sleep 120
done
say "score man rc $src: $(cat $D/vbench/man-*.log 2> /dev/null | grep -c '^VB ') VB rows"
python3 $S/table1756.py $D man woman --json $D/verdict.json > $D/table-all.md 2>&1; say "table all rc $?"
say "REDO END frc=$frc src=$src"
[ $frc = 0 ] && [ $src = 0 ]
