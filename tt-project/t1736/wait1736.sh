#!/bin/bash
# Task 1736, wait probe (read-only): exit 0 once the picture-line rule table of the SOL arm is written, or the chain
# has ended whatever its outcome; exit 1 while neither. Usage: wait1736.sh [<chain name, default pic1736sol2>]
L=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6806/${1:-pic1736sol2}
if [ -e "$L.rc" ] || grep -q 'PIC1736_RULE\|PIC1736_END' "$L.log" 2> /dev/null; then
  echo "t1736 picture-line table of the SOL arm: ready or chain ended"; exit 0
fi
echo "t1736 picture-line table of the SOL arm: not yet"; exit 1
