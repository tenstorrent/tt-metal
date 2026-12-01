#!/bin/bash
# Task 1092: the fur window, PSNR and look sheets, one process at a time through fasth3-cpu. rec1092.sh rec|new
# (windows.json must hold the clip's window before `fur` runs on it; a clip without one is skipped.)
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
W=${1:-rec}
for step in stills boxes fur psnr looks; do
  "$P/harness/bin/fasth3-cpu" "$PY" "$P/t1092/m1092.py" "$step" "$W" || { echo "step $step failed"; exit 1; }
  echo "step $step done $(TZ=America/Los_Angeles date '+%H:%M PST')"
done
