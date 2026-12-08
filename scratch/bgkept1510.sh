#!/bin/bash
# Task 1510: background row (bgkept.py) for ON and OFF arms at 15 s, after qual1510.sh made the raw clips.
# usage: bgkept1510.sh <ON label> <OFF label>
ON=$1; OFF=$2
R=/home/smarton/fasth3/data/t1510/post/$ON-vs-$OFF
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p "$R/bgkept"
for s in 44 42 43; do for a in "$ON" "$OFF"; do
  n=$a-ex4s-n362-f6-e-s$s; o=$R/bgkept/$n-raw.json
  [ -s "$o" ] || { "$CPU" "$PY" -I /home/smarton/chat-run/bgkept.py "$R/clips/$n-raw.mp4" > "$o.tmp" 2> "$R/bgkept/$n.err" && mv "$o.tmp" "$o"; }
  echo "$(date '+%H:%M:%S') $n rc=$? $(tail -c 300 "$o" 2>/dev/null | tr '\n' ' ')"
done; done
