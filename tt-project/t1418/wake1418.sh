#!/bin/bash
# wake1418.sh: the mechanical part of task 1418's wake, CPU only (heavy commands through harness/bin/fasth3-cpu;
# outputs kept, so a rerun resumes). Writes /home/smarton/fasth3/private/mystic-chili/rows/WAKE.txt:
#   job results, records (wake1418.py), the measures table (table1418.py), one-frame-cut and near-copy rows with
#   Chili's beside, fur rows of the first second (furall1418.sh), and builds the seed 44 / 42 / 43 look sheets and
#   chest crops of the prompt arms and H4x beside Chili and the served arm, and the stacked page clips (colour over
#   its diff video) of every start-picture arm.
set -u
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; T=$P/t1418; PY=$G/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/t1418; R=/home/smarton/fasth3/private/mystic-chili; PIC=/home/smarton/chat-run/chili/ex4-first.jpg
W=$R/rows/WAKE.txt; mkdir -p "$R/look" "$R/crops/chest" "$R/log"
exec 8> "$T/wake.lock"; flock 8
{
echo "wake1418 $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')"
echo "== job results"; cat "$T"/a.results "$T"/p.results "$T"/c.results 2>/dev/null; ls "$T" | grep -E '^post\..*done|^go.*done' | tr '\n' ' '; echo
"$PY" -I "$T/wake1418.py"
echo "== measures (table1418.py)"
tags=$(ls "$R/rows/arms" | sed -n 's/\.first\.txt$//p' | tr '\n' ' ')
"$PY" -I "$T/table1418.py" "$R/rows/arms" $tags
echo "== measures, reference rows"; "$PY" -I "$T/table1418.py" "$R/rows/base" chili-s44-re chili-s42-re chili-s43-re served-s44-re served-s42-re served-s43-re 2>&1
bash "$T/furall1418.sh" 10
} > "$W.tmp" 2>&1
mv "$W.tmp" "$W"
arm() { [ -s "$D/out/mys/mys-$1.yuv" ] && echo "$2=$D/out/mys/mys-$1.yuv"; }
clip() { [ -s "$R/clips/mys-$1-raw.mp4" ] && echo "$2=$R/clips/mys-$1-raw.mp4"; }
for s in 44 42 43; do
  a="chili=$D/dec/chili-s$s.yuv $(arm ex4-10-S-s$s S) $(arm ex4nc-10-S-s$s N) $(arm ex4st-10-S-s$s T) $(arm ex4ncst-10-S-s$s NT) $(arm ex4-10-H4x-s$s H4x)"
  for f in 24 101 102 120 200; do
    o=$R/look/prompt-s$s-f$f.png; [ -s "$o" ] || "$CPU" "$PY" -I "$T/look1418.py" "$o" $f $a >> "$R/log/wake.log" 2>&1 </dev/null
  done
  c="chili=/home/smarton/chat-run/cb/b1/chili-s$s.mp4 $(clip ex4-10-S-s$s S) $(clip ex4nc-10-S-s$s N) $(clip ex4st-10-S-s$s T) $(clip ex4ncst-10-S-s$s NT) $(clip ex4-10-H4x-s$s H4x)"
  [ -s "$R/crops/chest/prompt-s$s.jpg" ] || BOX=250,500,160,120 SCALE=3 "$CPU" "$PY" -I "$T/furcrop1418.py" "$R/crops/chest/prompt-s$s" "$PIC" $c >> "$R/log/wake.log" 2>&1 </dev/null
  for t in ex4-10-S ex4nc-10-S ex4st-10-S ex4ncst-10-S ex4-10-H4x; do
    [ -s "$R/clips/mys-$t-s$s-raw.mp4" ] && bash "$T/page1418.sh" "mys-$t-s$s-raw" >> "$R/log/wake.log" 2>&1
  done
done
{ echo "== look sheets"; ls "$R/look" | grep '^prompt-' | tr '\n' ' '; echo; echo "== chest crops"; ls "$R/crops/chest" | grep '^prompt-' | tr '\n' ' '; echo
  echo "== page stacks"; ls "$R/page" | tr '\n' ' '; echo; echo "wake1418 done $(TZ=America/Los_Angeles date '+%H:%M PST')"; } >> "$W"
touch "$T/wake.done"
