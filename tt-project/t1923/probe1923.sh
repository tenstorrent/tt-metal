#!/bin/bash
# Task 1923 wait probe (read only): 0 once the raw and 0.25 clips of every arm and seed have their rows (36), or
# the fetch chain has ended; 1 while not.
D=/home/smarton/fasth3/data/t1923/clips
n=$(grep -c -E '"sharpen": (0\.0|0\.25),' $D/measures.jsonl 2> /dev/null)
if [ "${n:-0}" -ge 36 ] || [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/7557/t1923-fetch.rc ]; then
  echo "t1923: the clips' rows are in (or the fetch chain ended)"; exit 0
fi
echo "t1923: waits for the fetch of the exported clips from yyz2-d30u08 and their rows"; exit 1
