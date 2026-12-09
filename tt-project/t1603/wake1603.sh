#!/bin/bash
# wake1603.sh: read-only wake probe of task 1603. Exit 0 once after1603 has ended (clips measured), or once a lane of
# bin/fasth3-lanes.txt has its READY file while the render chain has not ended; else 1 with one fixed line.
T=/home/smarton/fasth3/tt-metal/tt-project
[ -e $T/state/runs/6055/after1603.rc ] && { echo "task 1603: after1603 ended (rc $(cat $T/state/runs/6055/after1603.rc))"; exit 0; }
if [ ! -e $T/state/runs/6055/chain1603.rc ]; then
  while read -r al lock dir _; do
    case $al in ''|\#*) continue ;; esac
    case $dir in /*) ;; *) continue ;; esac
    if timeout 12 ssh -n -o BatchMode=yes -o ConnectTimeout=6 "$al" "test -e $dir/READY" 2>/dev/null; then echo "task 1603: lane $al is READY"; exit 0; fi
  done < $T/harness/bin/fasth3-lanes.txt
fi
echo "task 1603 waits: renders (blx04 paused for FastH3, no lane READY) or their measures"; exit 1
