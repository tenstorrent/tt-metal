#!/bin/bash
# probe1940.sh: retry_when of task 1940's hand-off of 17:10 PST 12-15. Read-only, no ssh.
# Exit 0 once the tail decode is pulled and measured on blx04, the watcher has ended, or the time bound has passed.
L=/home/smarton/fasth3/data/t1940/c31
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7720
BOUND=${1:-0}
if grep -q '^dev-s42-tail22' "$L/PULLED" 2>/dev/null && [ -s "$L/exp/dev-s42-tail22/shim-k25.txt" ]; then echo "t1940: tail decode pulled and measured"; exit 0; fi
if [ -e "$R/t1940-watch.rc" ]; then echo "t1940: watcher ended rc $(cat "$R/t1940-watch.rc")"; exit 0; fi
if [ "$BOUND" -gt 0 ] && [ "$(date +%s)" -ge "$BOUND" ]; then echo "t1940: time bound passed"; exit 0; fi
echo "t1940: waits on the tail decode of yyz2-c31u02 (pull and measure on blx04)"; exit 1
