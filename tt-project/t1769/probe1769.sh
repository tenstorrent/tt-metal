#!/bin/bash
# Task 1769, read-only: exit 0 when yyz2-d30u08's lock is free, nobody waits in its queue and task 1770's chain of
# run 6991 has ended; else exit 1 with one fixed line.
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08; Q=/home/smarton/.tt-project/locks/$BOX/$BOX.queue
out=$(timeout 40 $P/harness/bin/ttp lock --probe $BOX 2>&1); rc=$?
if [ $rc -ne 0 ] || echo "$out" | grep -qE 'busy|waiting' || [ -n "$(ls -A $Q 2> /dev/null)" ] \
    || [ ! -e $P/state/runs/6991/chain1770.rc ]; then
    echo "task 1769 waits: yyz2-d30u08 is held or has a queue (tasks 1770, 1771, 1764, 1768 and Quad go first)"; exit 1
fi
echo "yyz2-d30u08 free, no queue"; exit 0
