#!/bin/bash
# rowsall1520.sh: after each chain job ends, read its shapes on the CPU: per shape and seed the rows line
# (ON = arm 2p, OFF = arm 2o), a contact sheet and the 2x2 difference video. Skips what is already made, so a
# rerun resumes. $1: the jobs to read (default "1 2 3 4"). Writes $DST/ROWS.txt (one line per pair),
# $DST/MISSING.txt and, at its end, rows1520.j<jobs>.done.
set -u
T=$(cd "$(dirname "$0")" && pwd)
OUT=/home/smarton/fasth3/data/t1520/out/v1t
FR=/home/smarton/fasth3/data/t1520/frames
DST=/home/smarton/fasth3/private/erosmax-colour/t1520
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
JOBS=${1:-1 2 3 4}; TAG=$(echo $JOBS | tr -d " ")
mkdir -p "$DST"; rm -f "$T/rows1520.j$TAG.done"
pairs() { tr ',' '\n' < "$T/plan-j$1.txt" | grep -- '-2p-' | grep -v -- '-w$'; }
for pass in rows video; do
  for j in $JOBS; do
    until [ -e "$T/chain1520.j$j.ok" ] || [ -e "$T/chain1520.done" ]; do sleep 30; done
    for tok in $(pairs $j); do
      size=$(echo "$tok" | cut -d- -f3); W=${size%x*}; H=${size#*x}
      on=$OUT/v1t-$tok.yuv; off=$OUT/v1t-${tok/-2p-/-2o-}.yuv; name=${tok/-f8-2p/}
      if [ ! -s "$on" ] || [ ! -s "$off" ]; then
        grep -qsxF "$tok" "$DST/MISSING.txt" || echo "$tok" >> "$DST/MISSING.txt"; continue
      fi
      if [ $pass = rows ]; then
        [ -s "$DST/$name.json" ] || "$CPU" "$PY" "$T/rows1520.py" rows "$name" $W $H "$FR/ex4-first-$size.png" \
          "$on" "$off" "$DST/$name.json" >> "$DST/ROWS.txt" 2>> "$DST/rows.err"
        [ -s "$DST/$name.png" ] || "$CPU" "$PY" "$T/rows1520.py" sheet "$name" $W $H "$FR/ex4-first-$size.png" \
          "$on" "$off" "$DST/$name.png" > /dev/null 2>> "$DST/rows.err"
      else
        [ -s "$DST/$name.mp4" ] || "$CPU" bash "$T/video1520.sh" $W $H "$on" "$off" "$DST/$name.mp4" \
          > /dev/null 2>> "$DST/rows.err"
      fi
    done
    [ $pass = rows ] && touch "$T/rows1520.j$j.rows"
  done
done
date '+%F %T' > "$T/rows1520.j$TAG.done"
