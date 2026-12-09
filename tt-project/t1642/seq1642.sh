#!/bin/bash
# Task #1642: the two author's-tree orders one after the other, one FastH3 job at a time on the blx04 broker (chainfl1642.sh
# for both): first the 10 s start-picture clips of task 1623's base arm for the camera read (coordinator update of
# 08:22 EST 12-09: a decision hangs on it), then the 15 s first+last job (update of 07:45 EST).
# Each chain's exit code goes to <chain folder>/<name>.rc. Exit 0 = both chains ended with their clips (the first+last
# chain may end 2: the 768x1344 clip did not fit its one job); else 1. After a device fault (99) or refused submits (12)
# in the first chain the second does not start.
D=/home/smarton/fasth3/tt-metal/tt-project/t1642; C=/home/smarton/fasth3/data/t1642/chain
cd /home/smarton/fasth3/tt-metal || exit 13
mkdir -p $C || exit 3
# the strict update guard has waited since 08:18 EST (the first launch); 25 min more, to about 08:53 EST, passes the end
# of the serving window that began at 08:19 EST (the gap in which the broker update can be installed)
export GUARD_MAX=${GUARD_MAX:-1500}
CHAIN_KIND=cam bash $D/chainfl1642.sh cam1 flasha-cam10 "ex4s-n243-f6-a-s42,ex4s-n243-f6-a-s43,ex4s-n243-f6-a-s45" 3; a=$?
echo $a > $C/cam1.rc
b=none
if [ $a != 99 ] && [ $a != 12 ]; then
  CHAIN_KIND=fl bash $D/chainfl1642.sh fl1 flasha-fl15 "ex4s-z1536x672-n362-f6-e-s44,ex4s-z768x1344-n362-f6-e-s44" 3; b=$?
  echo $b > $C/fl1.rc
fi
echo "seq1642: camera chain $a, first+last chain $b"
[ $a = 0 ] && { [ $b = 0 ] || [ $b = 2 ]; }
