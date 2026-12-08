#!/bin/bash
# retry_when of task 1510's landing wait: 0 once chain1510d (the exact-head job on the land head) has ended or its
# driver is gone, and the VBench list vb1510 has ended or its driver is gone; 1 while either runs. Read-only.
D=$(cd "$(dirname "$0")" && pwd); RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs
c=0; v=0
grep -q 'CHAIN1510D DONE' /home/smarton/fasth3/data/t1510/RESULT4.txt 2>/dev/null && c=1
p=$(cat $D/chain1510d.pid 2>/dev/null)
[ -n "$p" ] && tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q 'chain1510d.sh ' || c=1
[ -e $RUN/5670/vb1510.rc ] && v=1
tr '\0' ' ' < /proc/3352496/cmdline 2>/dev/null | grep -q 'fasth3-score' || v=1
[ $c = 1 ] && [ $v = 1 ] && { echo "chain1510d and vb1510 have ended"; exit 0; }
echo "waits: chain1510d on the blx04 broker and the VBench list vb1510 on the scoring host"; exit 1
