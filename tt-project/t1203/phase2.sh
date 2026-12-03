#!/bin/bash
# phase2.sh: run by after1203.sh once the LightX2V chain has ended and its export is written: the join readings of that
# chain (read1203.sh lx), so they exist when the next run wakes on after1203.done.
B=/home/smarton/fasth3/tt-metal/tt-project
[ "$(ls /home/smarton/fasth3/data/t1203/out/lxhc/lxhc-ex4s-n243-f4-e-s44-k*.json 2>/dev/null | grep -c .)" -ge 4 ] || { echo "phase2: fewer than 4 LightX2V clips, nothing read"; exit 0; }
$B/harness/bin/fasth3-cpu bash $B/t1203/read1203.sh lx
