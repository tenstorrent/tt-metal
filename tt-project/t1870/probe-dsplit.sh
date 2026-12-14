#!/bin/bash
# t1870: retry_when probe (read-only, project root). Exit 0 once frames 120 and 24 of the authors' decode are on
# yyz2-d26u08, or at 07:15 PST 12-14 (the rows are promised by 08:00 PST: the wake then sends what is there).
# Exit 1 while not yet (the same line each time); ssh failing gives 255 and keeps the wait asleep.
D=/home/smarton/fasth3-t1870/dsplit/out/v6
if [ "$(date +%s)" -ge 1797261300 ]; then echo "task 1870: 07:15 PST reached, send the decode rows that are there"; exit 0; fi
timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d26u08 "test -e $D/auth-f024-rgb.npy && test -e $D/auth-f120-rgb.npy"
rc=$?
if [ $rc -eq 0 ]; then echo "task 1870: frames 120 and 24 of the authors' decode are on yyz2-d26u08"; exit 0; fi
[ $rc -eq 255 ] && exit 255
echo "task 1870 waits on frames 120 and 24 of the authors' decode on yyz2-d26u08"; exit 1
