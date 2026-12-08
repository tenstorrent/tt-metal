#!/bin/bash
# probe1510.sh: read-only wait probe of task 1510's landing. Exit 0 once the head-check chain has ended and
# Flash's 15 s floor rung (113664, task 1488) is on origin/ltx-rt as the project root sees it, or task 1488 has
# ended without it (done or failed: the wake then says so and names the floor-off A/B); else 1.
ROOT=/home/smarton/fasth3/tt-metal
grep -q "CHAIN1510C DONE" /home/smarton/fasth3/data/t1510/RESULT3.txt 2>/dev/null || { echo "waiting: head-check chain1510c on the blx04 broker"; exit 1; }
if git -C $ROOT show origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py 2>/dev/null | grep -q 113664; then
  echo "ready: chain1510c ended and the 15 s floor rung is on origin/ltx-rt"; exit 0
fi
if timeout 30 $ROOT/tt-project/harness/bin/ttp task FastH3 show 1488 2>/dev/null | head -3 | grep -qE "status: (done|failed)"; then
  echo "ready: chain1510c ended and task 1488 ended without the 15 s floor rung on origin/ltx-rt"; exit 0
fi
echo "waiting: task 1488's 15 s floor rung (113664) on origin/ltx-rt"; exit 1
