#!/usr/bin/env bash
# t2075 wait probe (read-only): exit 0 once the dec1 device job has its rows or cannot give them, or the
# chain is over, or it is 14:55 PST 12-17 (so the rows due 15:30 PST are written from whatever is there).
O=/home/smarton/fasth3/data/t2075/out/dec1
if [ -e $O/complete-dec1 ] || [ -e $O/failed-dec1 ] || [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/8447/chain2075.rc ] || [ "$(date +%s)" -ge 1797548100 ]; then
    echo "t2075: the dec1 device job is over or the 14:55 PST limit passed"
    exit 0
fi
echo "t2075: waiting for the dec1 device job on the blx04 broker (or 14:55 PST)"
exit 1
