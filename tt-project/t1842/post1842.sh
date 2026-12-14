#!/bin/bash
# post1842.sh: the quality rows of the 4-forward floor pairs of task 1842 (tree 721c4cfd08d2: c4o against c4, cs4o against cs4; rows in $D/4f) (CPU only, the project host). Run from tt-metal as
#   tt-project/harness/bin/fasth3-cpu tt-project/t1842/post1842.sh
# Two cells of RULE-1809.txt, each as served (A) against the arm (B), seeds 42 43 44, tree 13e7d49f9579:
#   voice: c against d, pictures in/voice;  sheet: cs against ds, pictures in/pics.
# 1) the two measure tools from origin/ltx-rt into $D/tools; 2) per cell and seed the five measures of
#    tt-project/t1738/post1738.sh (first_frames, picture_offsets, still_flicker, background stability, last-frame
#    PSNR) into $D/measures.jsonl, each pair after its marker line; 3) the sound of each of the 12 clips
#    (tt-project/t1713/audio1713k.py) into $D/audio.jsonl; 4) judge1809.py writes $D/ROWS-floor.md.
# Both jsonl files start fresh each run. One process at a time. A failing call is recorded as
# {"ERR": step, "pair": .., "rc": N} in the jsonl and the script goes on.
# Exit: 0 all steps ran, 1 a step failed, 3 a clip or a picture is missing (nothing is written then).
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; H=$P/t1842
D=/home/smarton/fasth3/data/flash-ref-overhead; C=$D/clips/tree-721c4cfd08d2; F=$D/4f; T=$D/tools
O=$F/measures.jsonl; A=$F/audio.jsonl; E=$F/measures.err
PY=$R/python_env/bin/python
SEEDS="42 43 44"; CELLS="voice sheet"
fail=0; mkdir -p $F
say() { echo "post1842 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
cell() { # cell <name>: the as-served arm, the arm and the pictures' folder of a cell
  case $1 in
    voice) AS=c4o; ARM=c4; PICS=$D/in/voice ;;
    sheet) AS=cs4o; ARM=cs4; PICS=$D/in/pics ;;
  esac
}
run() { # run <jsonl> <step> <pair> <command...>: the command's stdout to the jsonl; a failure is recorded, not fatal
  local to=$1 step=$2 pair=$3 out rc; shift 3
  out=$("$@" 2>> $E); rc=$?
  [ -z "$out" ] || printf '%s\n' "$out" >> $to
  [ $rc = 0 ] && return 0
  echo "{\"ERR\": \"$step\", \"pair\": \"$pair\", \"rc\": $rc}" >> $to
  say "FAILED $step $pair rc=$rc (stderr in $E)"; fail=1
}

missing=0
for c in $CELLS; do
  cell $c
  for f in $PICS/first.png $PICS/last.png; do [ -s $f ] || { echo "post1842: missing $f"; missing=1; }; done
  for s in $SEEDS; do for x in $AS $ARM; do
    [ -s $C/$x-s$s.mp4 ] || { echo "post1842: missing $C/$x-s$s.mp4"; missing=1; }
  done; done
done
[ $missing = 0 ] || { say "a clip or a picture is missing, nothing run"; echo "post1842 END rc=3"; exit 3; }

say "1 tools from origin/ltx-rt"
mkdir -p $T
for f in h3_clip_measures.py h3_bg_stability.py; do
  git -C $R show origin/ltx-rt:models/tt_dit/tests/models/ltx/tools/$f > $T/$f.tmp && [ -s $T/$f.tmp ] && mv $T/$f.tmp $T/$f \
    || { rm -f $T/$f.tmp; say "FAILED fetch of $f"; fail=1; }
done

: > $O; : > $E
for c in $CELLS; do
  cell $c
  for s in $SEEDS; do
    a=$C/$AS-s$s.mp4; b=$C/$ARM-s$s.mp4; p="$c s$s"
    say "2 measures $p: $AS-s$s against $ARM-s$s"
    echo "{\"PAIR\": \"$c\", \"seed\": $s, \"a\": \"$a\", \"b\": \"$b\"}" >> $O
    run $O first_frames "$p" $PY $T/h3_clip_measures.py first_frames $a $b --pic $PICS/first.png
    run $O picture_offsets "$p" $PY $T/h3_clip_measures.py picture_offsets $a $b --pic $PICS/first.png
    run $O still_flicker "$p" $PY $T/h3_clip_measures.py still_flicker $a $b
    run $O bg_stability "$p" $PY $T/h3_bg_stability.py --pair $a $b
    run $O last_frame "$p" $PY $P/t1713/last1713f.py $PICS/last.png $a $b
  done
done
say "2 measures done: $(grep -c '"PAIR"' $O) pairs, $(grep -c '"ERR"' $O) failed calls"

say "3 sound of the 12 clips"
: > $A
for c in $CELLS; do
  cell $c
  for s in $SEEDS; do for x in $AS $ARM; do
    run $A audio "$x-s$s" $PY -I $P/t1713/audio1713k.py $C/$x-s$s.mp4
  done; done
done
say "3 sound done: $(grep -c '"clip"' $A) rows, $(grep -c '"ERR"' $A) failed calls"

say "4 judge1809.py"
$PY -I $H/judge1842.py 2> $F/judge.err; rc=$?
[ $rc = 0 ] || { say "FAILED judge rc=$rc: $(tail -n 3 $F/judge.err | cut -c1-300)"; fail=1; }
say "rows: $F/ROWS-floor.md"
echo "post1842 END rc=$fail"
exit $fail
