#!/bin/bash
# measure1623.sh <arm label>...: sway.py (phase correlation) and xc.py (gradient cross-correlation) of the sign crop
# against frame 0 on the three check clips of each arm. Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1623/measure1623.sh ...
P=/home/smarton/fasth3/tt-metal; C=/home/smarton/fasth3/data/t1623/clips; PY=$P/python_env/bin/python
for a in "$@"; do
  f=(); for s in 42 43 45; do f+=($C/$a/$a-ex4s-n243-f6-a-s$s.mp4); done
  $PY $P/tt-project/t1623/sway.py "${f[@]}" > $P/tt-project/t1623/sway-$a.txt 2>&1
  $PY $P/tt-project/t1623/xc.py "${f[@]}" > $P/tt-project/t1623/xc-$a.txt 2>&1
done
