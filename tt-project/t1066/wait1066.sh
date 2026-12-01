#!/usr/bin/env bash
# t1066: the probe of the task's last wait (retry_when). Exit 0 = run final1066.py now: the VBench list and the
# scoring pass after it have ended, or the coordinator's deadline for VBench (23:30 PST 11-30) has passed.
# Exit 1 = not yet. Exit 4 = the scoring pass ended with a failure (wakes a worker run).
cd /home/smarton/fasth3/tt-metal || exit 2
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check tt-project/state/runs/3876/after1066.rc >/dev/null 2>&1
rc=$?
n=$(grep -l '^VB ' /home/smarton/fasth3/data/t1066/vb/*.log 2>/dev/null | wc -l)
if [ "$rc" -ne 1 ]; then
    echo "t1066: the scoring pass after1066 ended (check rc=$rc), VBench $n of 44 clips"
    exit "$rc"
fi
if [ "$(date +%s)" -ge 1796110200 ]; then
    echo "t1066: 23:30 PST passed, VBench $n of 44 clips scored, the list still runs"
    exit 0
fi
echo "t1066: waiting on the VBench list on blx04, $n of 44 clips scored"
exit 1
