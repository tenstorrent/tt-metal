#!/bin/sh
# Wake probe of task 1612 (read-only): exit 0 once the 8-step chain on yyz2-d30u08 has its rows or ended, or the
# time for the next o639 progress entry has come; exit 1 with one fixed line while not.
l=tt-project/state/runs/6132/chain1612d.log
t=${1:-1796813700}
if grep -q HF_ROWS_READY "$l" 2>/dev/null; then echo "t1612: 8-step rows are ready"; exit 0; fi
if test -e tt-project/state/runs/6132/chain1612d.rc; then echo "t1612: chain1612d ended"; exit 0; fi
if ! test -d /proc/2038361; then echo "t1612: chain1612d is gone"; exit 0; fi
if test "$(date +%s)" -ge "$t"; then echo "t1612: time for the progress entry"; exit 0; fi
echo "t1612: 8-step jobs on yyz2-d30u08 not done"; exit 1
