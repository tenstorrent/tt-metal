#!/bin/bash
# tail1792.sh (box side, task 1792): the order of 17:46 PST 12-13 puts the 6-step first + last render last.
# The running queue (detach/queue.pid) skips it through the file defer (job1792.sh) and goes on with the 4-step
# renders. This script waits until that queue has ended; if it ended with rc 0 it removes the file defer and runs
# the 6-step first + last render as a queue of its own. One render at a time: it starts nothing while the first
# queue lives, and nothing after a queue that stopped (rc 75 = yielded: start again with send1792.sh queue).
T=$(cd "$(dirname "$0")/.." && pwd); Q=$T/detach; P=$(cat $Q/queue.pid)
echo $$ > $Q/tail.pid
echo "$(date -u +%FT%TZ) tail: waits for the queue (pid $P), then fl f6" >> $Q/queue.log
while [ -d /proc/$P ] && grep -qa queue1792.sh /proc/$P/cmdline 2> /dev/null; do sleep 20; done
rc=$(cat $Q/queue.rc 2> /dev/null || echo none)
if [ "$rc" != 0 ]; then echo "$(date -u +%FT%TZ) tail: the queue ended with rc $rc: fl f6 is not started" >> $Q/queue.log; exit 0; fi
rm -f $T/defer
echo "$(date -u +%FT%TZ) tail: the queue ended with rc 0: fl f6 starts" >> $Q/queue.log
JOBS=fl:6 exec bash $T/bin/queue1792.sh
