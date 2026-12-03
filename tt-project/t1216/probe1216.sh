#!/bin/bash
# probe1216.sh [<clips, default 4>]: read-only wait probe of task #1216's chain. Exit 0 once that many clips are kept
# or the detached chain has ended (whatever its outcome), 1 while it waits.
R=/home/smarton/fasth3/data/t1216/out/hfhc; RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4447/hfchain.rc
n=$(ls $R/*-k[1-8].json 2>/dev/null | grep -c . || true)
if [ -f "$RC" ]; then echo "task #1216 chain ended (rc $(head -c 20 "$RC")): $n of 8 clips kept"; exit 0; fi
if [ "$n" -ge "${1:-4}" ]; then echo "task #1216: $n of 8 clips kept"; exit 0; fi
echo "task #1216 waits on its blx04 chain (broker): $n of 8 clips kept, needs ${1:-4}"; exit 1
