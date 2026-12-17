#!/bin/bash
# post2052.sh <cell voice|pics>: CPU only, project host. mp4s + look grids of the pair, then the five measures of
# post1809.sh and the sound read, for seeds 42 43 44 52, as served (<cell>-served) against pins (<cell>-pins).
# Run as: tt-project/harness/bin/fasth3-cpu tt-project/worktrees/t2052/tt-project/t2052/post2052.sh voice
set -u
CELL=${1:?cell}
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; W=$P/worktrees/t2052
Q=/home/smarton/fasth3/data/t2052; C=$Q/clips/$CELL; T=/home/smarton/fasth3/data/flash-ref-overhead/tools
O=$Q/measures-$CELL.jsonl; A=$Q/audio-$CELL.jsonl; E=$Q/measures-$CELL.err
PY=$R/python_env/bin/python
case $CELL in voice) PICS=$Q/in/voice ;; pics) PICS=$Q/in/pics ;; esac
mkdir -p $C
$PY -I $W/tt-project/t2052/exp2052.py $W $Q/out-pair $C $CELL-served:$CELL-pins || exit 1
AS=$CELL-served; ARM=$CELL-pins
: > $O; : > $E; : > $A
run() { local to=$1 step=$2 pair=$3 out rc; shift 3; out=$("$@" 2>> $E); rc=$?; [ -z "$out" ] || printf '%s\n' "$out" >> $to
  [ $rc = 0 ] || echo "{\"ERR\": \"$step\", \"pair\": \"$pair\", \"rc\": $rc}" >> $to; }
for s in 42 43 44 52; do
  a=$C/$AS-s$s.mp4; b=$C/$ARM-s$s.mp4; p="$CELL s$s"
  echo "{\"PAIR\": \"$CELL\", \"seed\": $s, \"a\": \"$a\", \"b\": \"$b\"}" >> $O
  run $O first_frames "$p" $PY $T/h3_clip_measures.py first_frames $a $b --pic $PICS/first.png
  run $O picture_offsets "$p" $PY $T/h3_clip_measures.py picture_offsets $a $b --pic $PICS/first.png
  run $O still_flicker "$p" $PY $T/h3_clip_measures.py still_flicker $a $b
  run $O bg_stability "$p" $PY $T/h3_bg_stability.py --pair $a $b
  run $O last_frame "$p" $PY $P/t1713/last1713f.py $PICS/last.png $a $b
  for x in $AS $ARM; do run $A audio "$x-s$s" $PY -I $P/t1713/audio1713k.py $C/$x-s$s.mp4; done
done
echo "post2052 END $CELL"
