#!/bin/bash
# parse791.sh: host only, no device. Turns the profiler csv of every finished profile job of task #791 (blx04's
# run791.sh profile) into zones.json with prof791.py, then packs the csv. Safe to run again: done folders are skipped.
D=/home/smarton/fasth3/tt-metal/tt-project/t791; R=/home/smarton/fasth3/data/t791
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
for d in $R/prof_*/*/; do
  [ -e $d/ops.complete ] || continue
  csv=$(ls $d/prof/.logs/profile_log_device.csv $d/prof/profile_log_device.csv 2>/dev/null | head -1)
  [ -n "$csv" ] || continue
  if python $D/prof791.py "$csv" $d/zones.json > $d/zones.txt 2>&1; then gzip -1 -f "$csv"; echo "[parse791] $d ok"; else echo "[parse791] $d FAILED: $(tail -1 $d/zones.txt)"; fi
done
