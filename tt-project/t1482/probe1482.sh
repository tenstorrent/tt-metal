#!/bin/bash
# probe1482.sh <name>: read-only wait probe of chain1482.sh <name>. Exit 0 when the chain wrote its end marker, or
# when its driver is gone without one (killed, or the box rebooted: a run must then read the live state); exit 1
# while the driver still waits on the broker or its job runs.
D=$(cd "$(dirname "$0")" && pwd); N=${1:?name}
if [ -e $D/$N.done ]; then echo "chain1482 $N ended (rc $(cat $D/$N.done))"; exit 0; fi
p=$(cat $D/$N.pid 2>/dev/null)
if [ -n "$p" ] && tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q "chain1482.sh $N "; then
  echo "chain1482 $N: the driver waits on the blx04 broker or its job runs"; exit 1; fi
echo "chain1482 $N: the driver is gone and wrote no end marker"; exit 0
