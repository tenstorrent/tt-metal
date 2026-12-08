#!/bin/bash
# t1488: rule line 8 (background kept, bgkept.py kept_min) for the 15 s first + last pair, floor on against off.
# One fasth3-cpu process at a time; a rerun skips what is there.
R=/home/smarton/fasth3/data/t1488/post/flashon15-vs-flashoff15
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p "$R/bgkept"
for s in 44 42 43; do for a in flashon15 flashoff15; do
  n=$a-ex4s-n362-f6-e-s$s; o=$R/bgkept/$n-raw.json
  [ -s "$o" ] || { "$CPU" "$PY" -I /home/smarton/chat-run/bgkept.py "$R/clips/$n-raw.mp4" > "$o.tmp" 2> "$R/bgkept/$n.err" && mv "$o.tmp" "$o"; }
  echo "$(date '+%H:%M:%S') $n rc=$? $(tail -c 300 "$o" 2>/dev/null | tr '\n' ' ')"
done; done
