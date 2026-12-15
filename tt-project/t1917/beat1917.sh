#!/bin/bash
# task 1917: one model-free progress line for obligation o942 at a set time (AT, epoch), with the last block line of the two
# half-precision copies as evidence. Reads only. Ends early when the R3 row watcher has ended (it files its own progress).
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
AT=${AT:?epoch}; R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7531
while [ "$(date +%s)" -lt "$AT" ]; do
  [ -e $R/t1917-r3row.rc ] && { echo "beat: the R3 row watcher has ended"; exit 0; }
  sleep 60
done
line() { timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $1 "tail -c 4000 $2 | tr '\r' '\n' | grep -a 'block' | tail -1 | cut -c1-110" 2> /dev/null; }
A=$(line yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/cpu1917/detach/t1917-r3b.log)
B=$(line yyz2-d35u02 /mnt/raid/smarton/fasth3-d35u02/cpu1917/detach/t1917-r3c.log)
ttp obligation progress o942 "$(TZ=America/Los_Angeles date '+%H:%M PST'): half-precision run, forward 1 still going on both boxes. yyz2-c21u08: ${A:-no read}. yyz2-d35u02: ${B:-no read}"
