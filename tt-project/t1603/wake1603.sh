#!/bin/bash
# wake1603.sh: read-only wake probe of task 1603. Exit 0 once after1603 has ended (clips measured), or once a lane of
# bin/fasth3-lanes.txt has its READY file while the render chain has not ended and blx04 is paused for FastH3 (the
# chain then cannot go on there); else 1 with one fixed line.
T=/home/smarton/fasth3/tt-metal/tt-project
[ -e $T/state/runs/6055/after1603.rc ] && { echo "task 1603: after1603 ended (rc $(cat $T/state/runs/6055/after1603.rc))"; exit 0; }
# the seed-44 rerun (m44b) is the first full run of the look step on the CPU host: when it failed, wake early to fix it
if [ -e $T/state/runs/6055/cpu1603-m44b.rc ] && [ "$(cat $T/state/runs/6055/cpu1603-m44b.rc)" != 0 ]; then echo "task 1603: the seed-44 rerun on the CPU host failed (rc $(cat $T/state/runs/6055/cpu1603-m44b.rc))"; exit 0; fi
ttp lock --probe blx04 > /dev/null 2>&1; pr=$?
if [ ! -e $T/state/runs/6055/chain1603.rc ] && [ $pr = 75 ]; then
  while read -r al lock dir _; do
    case $al in ''|\#*) continue ;; esac
    case $dir in /*) ;; *) continue ;; esac
    if timeout 12 ssh -n -o BatchMode=yes -o ConnectTimeout=6 "$al" "test -e $dir/READY" 2>/dev/null; then echo "task 1603: lane $al is READY"; exit 0; fi
  done < $T/harness/bin/fasth3-lanes.txt
fi
echo "task 1603 waits: the render chain on blx04, then the measures of its clips on yyz2-c31u02"; exit 1
