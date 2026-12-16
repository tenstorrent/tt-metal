#!/bin/bash
# probe1895b.sh [EPOCH]: the wake probe of task 1895 from 12:20 PST 12-16 (after probe1895.sh): both ex2 clips are
# rendered; what is open is the copy of ex2-s45's clip to the rows rig (rcopy3 of run 8070), its D-R calibration and
# the final step (finalwait3 of run 8036). One wait. exit 0 (wake) only when
#   (a) the final step has ended: rows/final/FINAL.txt is here, or finalwait3 has ended any way;
#   (b) the copy helper has ended without the calibration records (rows/ex2-s45/eps.json), or rows/ex2-s45/FAILED is here;
#   (c) the clock reaches EPOCH ($1).
# No wake for the calibration records alone: finalwait3 takes them itself within 5 min. exit 1 while none holds.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
L=/home/smarton/fasth3/data/t1895-author/rows; now=$(date +%s)
if [ -e "$L/final/FINAL.txt" ]; then echo "task 1895: rows/final/FINAL.txt is here: read it and finalwait3.log of run 8036, send the rows"; exit 0; fi
timeout 20 "$TTP" detach --check "$R/8036/finalwait3.rc" >/dev/null 2>&1; fw=$?
if [ $fw -ne 1 ] && [ $fw -ne 255 ] && [ $fw -ne 124 ]; then echo "task 1895: the final step of the author rows has ended (check rc $fw): read rows/final/FINAL.txt and finalwait3.log of run 8036, send the rows"; exit 0; fi
if [ -e "$L/ex2-s45/FAILED" ]; then echo "task 1895: rows/ex2-s45/FAILED is here: read it and rcopy3.log of run 8070"; exit 0; fi
if [ ! -e "$L/ex2-s45/eps.json" ]; then
  timeout 20 "$TTP" detach --check "$R/8070/rcopy3.rc" >/dev/null 2>&1; rc=$?
  if [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the copy helper rcopy3 of run 8070 has ended (check rc $rc) without rows/ex2-s45/eps.json: read its log, start author/rcopy1895.sh again"; exit 0; fi
fi
if [ -n "$1" ] && [ "$now" -ge "$1" ]; then echo "task 1895: time reached, read rcopy3.log of run 8070 and finalwait3.log of run 8036"; exit 0; fi
echo "task 1895: waits on the copy and calibration of ex2-s45 (rcopy3 of run 8070) and on the final step (finalwait3 of run 8036)"
exit 1
