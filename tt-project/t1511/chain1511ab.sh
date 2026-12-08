#!/bin/bash
# Task 1511: both dump cells, one blx04 job after the other (10 s, then 15 s). See chain1511a.sh.
D=$(cd "$(dirname "$0")" && pwd)
bash $D/chain1511a.sh 59c3debd2a7d 10; a=$?
bash $D/chain1511a.sh 59c3debd2a7d 15; b=$?
exit $((a > b ? a : b))
