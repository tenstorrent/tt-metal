#!/bin/bash
# retry_when of task 1510: 0 once chain1510 wrote its DONE line or its driver is gone, 1 while it runs.
D=$(cd "$(dirname "$0")" && pwd)
grep -q 'CHAIN1510 DONE' /home/smarton/fasth3/data/t1510/RESULT1.txt 2>/dev/null && { echo "chain1510 done"; exit 0; }
p=$(cat $D/chain1510.pid 2>/dev/null)
[ -n "$p" ] && tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q 'chain1510.sh ' ||
  { echo "chain1510 driver gone with no DONE line: relaunch it with tt-project/t1510/launch.sh"; exit 0; }
echo "waits: chain1510 broker jobs on blx04"; exit 1
