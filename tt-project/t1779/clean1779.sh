#!/bin/sh
# Removes task 1779's staged folder from yyz2-c21u08 once the box lock lets a CPU-only command in,
# then closes ledger entry 9997. Exit 75: the lock is busy (the detach retries it).
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
D=/mnt/raid/smarton/fasth3-c21u08/t1779
timeout 240 "$T" lock --cpu yyz2-c21u08 -- ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c21u08 "rm -rf $D && test ! -e $D && echo REMOVED $D"
rc=$?
[ "$rc" = 124 ] && exit 75
[ "$rc" = 0 ] || exit "$rc"
"$T" machines change close 9997
