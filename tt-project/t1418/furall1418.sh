#!/bin/bash
# furall1418.sh [10|4]: fur rows at frames 6, 12 and 24 for every raw clip of task 1418 (default the 10 s clips):
# the head window (rows/arms/<n>.fur.txt, written by post1418.sh) and the chest window (rows/chest/<n>.fur.txt,
# written here with chest1418.py). Rules: RULE-1418-ADDENDUM-FUR6.txt and RULE-1418-ADDENDUM-FUR6-CHEST.txt.
# Prints one table per window, tags <label>-<case>-<arm>-sNN, and the reference rows (Chili, TT Console, served
# export) of rows/chest-start.txt, chest-pinned.txt, fur6-start.txt and fur6-pinned.txt above them.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/t1418; R=/home/smarton/fasth3/private/mystic-chili
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; PIC=/home/smarton/chat-run/chili/ex4-first.jpg
len=${1:-10}; mkdir -p "$R/rows/chest"; head=""; chest=""
for c in "$R"/clips/*-"$len"-*-raw.mp4; do
  [ -s "$c" ] || continue
  n=$(basename "$c" -raw.mp4); tag=$(echo "$n" | sed "s/-$len-/-/"); o="$R/rows/chest/$n.fur.txt"
  [ -s "$o" ] || { "$P/harness/bin/fasth3-cpu" "$PY" -I "$T/chest1418.py" "$PIC" "$c" > "$o.tmp" 2>> "$R/rows/chest/err.log" </dev/null && mv "$o.tmp" "$o"; }
  [ -s "$o" ] && chest="$chest $tag=$o"
  [ -s "$R/rows/arms/$n.fur.txt" ] && head="$head $tag=$R/rows/arms/$n.fur.txt"
done
echo "== chest window (290,530,100,80), reference rows"; grep -hE '^(chili|ttconsole|served-export)' "$R/rows/chest-start.txt" "$R/rows/chest-pinned.txt"
echo "== chest window, our clips"; "$PY" -I "$T/fur6_1418.py" $chest
echo "== head window (100,330,320,240), reference rows"; grep -hE '^(chili|ttconsole|served-export)' "$R/rows/fur6-start.txt" "$R/rows/fur6-pinned.txt"
echo "== head window, our clips"; "$PY" -I "$T/fur6_1418.py" $head
