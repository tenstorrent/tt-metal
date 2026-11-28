#!/bin/bash
# Task 910 driver, run detached (ttp detach run910): the node pre-checks first, the inode clean-up second.
#   1. stage.sh PHASE=check: the seconds-long pre-check of each node, one at a time (a pre-check that has not
#      started 12 min after its submit is cancelled, our own run only).
#   2. rm910.sh: the clean-up. It starts 45 s after the first pre-check's submit instead of after the last
#      pre-check: at 18:49 PST 11-27 /data had 319,577 free inodes and was losing about 12,000 a minute, and a
#      pre-check that waits its 12 min on each node would leave nothing for any tenant's job. Every ssh that
#      writes takes the project's exabox lock, so the two never write at once; the pre-checks are first in its queue.
#   3. stage.sh again, only if a node passed its pre-check: its cold-start step and stage job (it adopts the
#      pre-check runs), after the clean-up so the stage job does not fail on a full /data.
# A relaunch resumes: stage.sh keeps its state files, rm910.sh skips what removed.txt shows GONE.
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t910
NODES="bh-glx-120-b04u08 bh-glx-110-a08u14 bh-glx-110-c04u02"
PHASE=check $T/stage.sh $NODES &
cp=$!
sleep 45
$T/rm910.sh tree:t772b src:t417 src:t482 src:t496 jit:t772b jit:t769b jit:t789 jit:t789b jit:t791 jit:t793 jit:t794 jit:t806
rrc=$?
wait $cp; crc=$?
echo "[run910 $(TZ=America/Los_Angeles date +%T) PST] pre-check phase rc=$crc, clean-up rc=$rrc: $(tail -1 $T/removed.txt 2>/dev/null)"
src=0
if [ $crc = 0 ] && ls $T/check-*.fit > /dev/null 2>&1; then $T/stage.sh $NODES; src=$?; fi
echo "[run910 $(TZ=America/Los_Angeles date +%T) PST] staging rc=$src"
[ $crc = 0 ] && [ $rrc = 0 ] && [ $src = 0 ]
