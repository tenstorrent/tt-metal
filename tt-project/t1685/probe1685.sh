#!/bin/bash
# Task 1685 wake probe (read-only): 0 once chain t1685w has ended, or once blx04 has taken no job by 00:40 EST 12-10.
cd /home/smarton/fasth3/tt-metal || exit 1
if tt-project/harness/bin/ttp detach --check tt-project/state/runs/6487/t1685w.rc >/dev/null 2>&1; then
    echo "t1685w: chain ended"; exit 0
fi
if [ ! -s tt-project/t1685/t1685w.ran ] && [ "$(date +%s)" -ge 1796881200 ]; then
    echo "t1685w: blx04 took no job in 60 minutes"; exit 0
fi
echo "t1685w: chain runs or waits on the blx04 broker"; exit 1
