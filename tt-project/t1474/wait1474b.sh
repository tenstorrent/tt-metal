#!/bin/bash
# Task 1474 wait probe (read-only): passes once the after-lanes job of run 5502 has ended, or at 01:30 PST 12-08.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5502
if [ -e "$R/after1474.rc" ]; then echo "wake: after1474 ended (rc $(head -c 8 "$R/after1474.rc" | tr -d '\n'))"; exit 0; fi
if [ "$(date +%s)" -ge 1796722200 ]; then echo "wake: 01:30 PST passed, after1474 still running"; exit 0; fi
echo "waiting: lanes i, j, k of task 1474 on the blx04 broker, then the CPU picture rows (after1474)"; exit 1
