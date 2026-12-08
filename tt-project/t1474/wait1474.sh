#!/bin/bash
# Task 1474 wait probe: model-free, read-only, under a second. Exit 0 once lane h ended (arm LB, 10 s and 5 s rows) and
# arm BD's 5 s chain has its marker (both written only by lanes started after the 21:36 PST reboot, from run 5468), or
# the lanes are gone without an end file, or the deadline passed; exit 1 while not, always with the same line.
#   wait1474.sh [deadline epoch]
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5468
T=/home/smarton/fasth3/tt-metal/tt-project/t1474
DEADLINE=${1:-1796722200}
if [ -e "$R/laneh1474.rc" ] && { [ -e "$T/bd5r.done" ] || [ -e "$R/lanei1474.rc" ]; }; then
  echo "wake: lane h ended (rc $(head -c 8 "$R/laneh1474.rc")), arm BD 5 s chain ended"; exit 0
fi
for LP in laneh:2812883 lanei:3726462; do
  L=${LP%%:*}; P=${LP##*:}
  if [ ! -e "$R/${L}1474.rc" ] && ! grep -qa "seq1474.sh" "/proc/$P/cmdline" 2>/dev/null; then
    echo "wake: $L is gone without an end file"; exit 0
  fi
done
if [ "$(date +%s)" -ge "$DEADLINE" ]; then echo "wake: deadline passed"; exit 0; fi
echo "waiting: blx04 broker jobs of lanes h and i of task 1474"; exit 1
