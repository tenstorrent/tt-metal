#!/bin/bash
# Task 1573's wait probe (read-only): exit 0 once the detached chain ended (it also ends itself, exit 75, when a yyz2 lane
# gets its READY marker: order o634), or once a lane is READY while the chain still runs; else 1.
# Lanes and their folders: harness/bin/fasth3-lanes.txt (alias, lock name, folder).
# Usage, from the project root: bash tt-project/t1573/wait1573.sh <chain rc file>
P=/home/smarton/fasth3/tt-metal/tt-project
$P/harness/bin/ttp detach --check "${1:?the rc file of the chain}" > /dev/null 2>&1; rc=$?
if [ $rc = 0 ] || [ $rc = 4 ]; then echo "wait1573: chain1573 ended"; exit 0; fi
while read -r a l f; do
  case $a in ''|\#*) continue ;; esac
  if timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=8 "$a" "test -e $f/READY" < /dev/null 2> /dev/null; then
    echo "wait1573: lane $a is READY"; exit 0
  fi
done < $P/harness/bin/fasth3-lanes.txt
echo "wait1573: chain1573 runs on the blx04 broker in turn; no yyz2 lane READY"; exit 1
