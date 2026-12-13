#!/bin/bash
# flick1762.sh: once post1762 has ended (one CPU process at a time per task), make the flicker views.
R=/home/smarton/fasth3/tt-metal; RC=$R/tt-project/state/runs/6992/post1762.rc
n=0; while [ ! -e "$RC" ] && [ $n -lt 300 ]; do sleep 20; n=$((n+1)); done
[ -e "$RC" ] || { echo "post1762 did not end in 100 min"; exit 1; }
exec $R/tt-project/harness/bin/fasth3-cpu bash /home/smarton/fasth3/private/flash-still/scripts/flickview.sh
