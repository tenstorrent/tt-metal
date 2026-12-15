#!/bin/bash
# task 1937, box side on yyz2-c21u08: put back <lane>/t1758/build. Class A removed it at 14:10 PST 12-15 as the build
# of a done task, but harness bin/fasth3-score-device (the scorer's device route, task 1855) reads it through
# t1758/drv/box1758.sh. That script's own asm mode makes it again: hard links to equal files of the lane's
# build-f1d42f712847 plus the staged archives in t1758/stage, every file checked by sha256. CPU only, nice 19.
# The marker DONE-build was left behind by the removal and says a build is there: it goes first (asm needs it gone
# and writes it again). The kernel cache t1758/cache/jit is made again by the next device job (mkdir -p there).
set -uo pipefail
M=/mnt/raid/smarton/fasth3-c21u08/t1758
[ "$(hostname -s)" = bh-glx-803-c21u08 ] || { echo "RESTORE_FAILED this is $(hostname -s)"; exit 2; }
[ -s $M/drv/box1758.sh ] && [ -d $M/stage ] || { echo "RESTORE_FAILED no $M/drv/box1758.sh or stage"; exit 3; }
if [ -e $M/build ]; then echo "RESTORE_SKIP $M/build is there"; exit 0; fi
if pgrep -u "$(id -u)" -f "box1758[.]sh (tt|folder|cpu|asm)" > /dev/null; then echo "RESTORE_BUSY a box1758.sh run is on"; exit 75; fi
mkdir -p $M/tmp
if [ -e $M/DONE-build ]; then echo "RESTORE marker out: $M/DONE-build"; rm -f -- "$M/DONE-build"; fi
echo "RESTORE asm start $(date -u +%H:%M:%SZ) free=$(df -BM --output=avail /mnt/raid | tail -1 | tr -d ' ')"
TMPDIR=$M/tmp nice -n 19 ionice -c3 bash $M/drv/box1758.sh asm; rc=$?
echo "RESTORE_END rc=$rc build=$([ -d $M/build ] && echo yes || echo no) marker=$([ -e $M/DONE-build ] && echo yes || echo no) free=$(df -BM --output=avail /mnt/raid | tail -1 | tr -d ' ') at $(date -u +%H:%M:%SZ)"
exit $rc
