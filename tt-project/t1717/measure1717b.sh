#!/bin/bash
# measure1717b.sh: the picture lines of the padding arms (task 1717 part B), flq against flp of the same seed and noise,
# with the ltx-rt tools of this worktree, one process at a time through fasth3-cpu. Appends JSON lines to
# /home/smarton/fasth3/data/t1717/padb/measures.jsonl and ends with a MEASURES-END line there. Judged by
# RULE-padding.txt and RULE-padding-arms.txt (lines 3 to 6).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t1717; TOOLS=$W/models/tt_dit/tests/models/ltx/tools
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
F=/home/smarton/fasth3/data/t1717/padb; C=$F/out/pad/clips; O=$F/measures.jsonl
PIC=/home/smarton/fasth3/data/t1663/stage/in/t1663/first.jpg; LAST=/home/smarton/fasth3/data/t1663/stage/in/t1663/last.jpg
n=0
for s in 42 43 44; do
  a=$C/flp-s$s.mp4; b=$C/flq-s$s.mp4
  [ -s $a ] && [ -s $b ] || continue
  n=$((n + 1))
  $CPU $PY $TOOLS/h3_clip_measures.py first_frames $a $b --pic $PIC >> $O 2>> $F/measures.err
  $CPU $PY $TOOLS/h3_clip_measures.py still_flicker $a $b >> $O 2>> $F/measures.err
  $CPU $PY $TOOLS/h3_bg_stability.py --pair $a $b >> $O 2>> $F/measures.err
  $CPU $PY $W/tt-project/t1717/last1717b.py $LAST $a $b >> $O 2>> $F/measures.err
done
echo "{\"MEASURES-END\": \"$(TZ=America/Los_Angeles date '+%H:%M PST')\", \"seeds\": $n, \"tools_commit\": \"$(git -C $W rev-parse --short=12 HEAD)\"}" >> $O
