#!/bin/bash
# measure1642.sh <label>=<out folder>...: the camera read of task 1642 (RULE-camera.txt). Task 1623's sway.py (phase
# correlation) and xc.py (gradient cross-correlation) of the sign crop against frame 0, both copied unchanged, on the
# 15 s clips of seeds 44, 42, 43 of each arm. xc.py takes its frame reader from tt-project/t1623/sway.py (same file).
# Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1642/measure1642.sh flasha-r1=/home/smarton/fasth3/data/t1642/out ...
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t1642; PY=$P/python_env/bin/python
cmp -s $D/sway.py $P/tt-project/t1623/sway.py && cmp -s $D/xc.py $P/tt-project/t1623/xc.py || { echo "measure1642: sway.py or xc.py differs from task 1623's"; exit 3; }
for a in "$@"; do
  l=${a%%=*}; o=${a#*=}; f=()
  for s in 44 42 43; do f+=($o/$l/$l-ex4s-n362-f6-a-s$s.mp4); done
  for x in "${f[@]}"; do [ -s "$x" ] || { echo "measure1642: no $x"; exit 3; }; done
  $PY $D/sway.py "${f[@]}" > $D/sway-$l.txt.tmp 2>&1 && mv $D/sway-$l.txt.tmp $D/sway-$l.txt || { echo "measure1642: sway failed on $l"; exit 4; }
  $PY $D/xc.py "${f[@]}" > $D/xc-$l.txt.tmp 2>&1 && mv $D/xc-$l.txt.tmp $D/xc-$l.txt || { echo "measure1642: xc failed on $l"; exit 4; }
done
