#!/bin/bash
# Task 1573's wait probe (read-only): exit 0 once the detached chain ended, or once a yyz2 lane has its READY marker
# while the chain still runs (coordinator update 00:30 EST 12-09: the remaining jobs then move there); else 1.
# Usage, from the project root: bash tt-project/t1573/wait1573.sh <chain rc file>
P=/home/smarton/fasth3/tt-metal/tt-project
if $P/harness/bin/ttp detach --check "${1:?the rc file of the chain}" > /dev/null 2>&1; then echo "wait1573: chain1573 ended"; exit 0; fi
for n in d30u08 c21u08 d26u08; do
  if timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=8 yyz2-$n "test -e /mnt/raid/smarton/fasth3-$n/READY" < /dev/null 2> /dev/null; then
    echo "wait1573: lane yyz2-$n is READY and chain1573 still runs"; exit 0
  fi
done
echo "wait1573: chain1573 runs on the blx04 broker in turn; no yyz2 lane READY"; exit 1
