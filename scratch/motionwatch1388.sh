#!/bin/bash
# Task 1388: waits for the dynamic_degree scores of served and h3c (seeds 42-51), then posts note
# `ROWS olderos-h3c-motion`. Ends at 20 of 20 scores, when both scoring drivers have ended, or at 07:30 PST 12-06
# with what is in. Started with ttp detach; it reads score logs and writes only its own text file and the note.
set -u
ROOT=/home/smarton/fasth3/tt-metal
WT=$ROOT/tt-project/worktrees/t1388
OUT=$WT/scratch/ROWS-h3c-motion.txt
DEADLINE=1796571000   # 2026-12-06 07:30 PST
[ -e "$OUT" ] && { echo "already posted: $OUT"; exit 0; }
while :; do
  n=$(python3 "$WT/scratch/motion1388.py" count)
  [ "${n:-0}" -ge 20 ] && { why="20 of 20 scores in"; break; }
  [ -e $ROOT/tt-project/state/runs/5033/vbten1388.rc ] && [ -e $ROOT/tt-project/state/runs/5053/vbh3c1388.rc ] && { why="both scoring drivers ended"; break; }
  [ "$(date +%s)" -ge $DEADLINE ] && { why="07:30 PST reached"; break; }
  sleep 60
done
python3 "$WT/scratch/motion1388.py" note > "$OUT.tmp" || exit 1
echo "Posted by task 1388's own script ($why); the worker reads it at its next wake and hands off." >> "$OUT.tmp"
ttp note "$(cat "$OUT.tmp")"
echo "note rc $? | $why | $(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')" >> "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
tail -3 "$OUT"
