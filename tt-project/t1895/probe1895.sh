#!/bin/bash
# Task 1895 wait probe (read only, model-free), as of run 7684 (2026-12-15 12:45 PST: ex5 s46 has ended and has no line any more, so nothing here connects to yyz2-c31u02 in the other project's window; 12:20 PST: order 6316: the ex2 pair on
# yyz2-d26u08 saves a state after every block, jobs ref-ex2-s45x (after the resume proof) / ref-ex2-s46w of run 7684; the calibration watch is
# calwatch2 of run 7684; ex5 s45 is stopped with its six forwards saved and gets its decode after Quad's window, so it
# has no line in the list below). New wakes: a GONE file of the waiter (author/blockwatch1895.sh, job blockwatch of
# run 7684): resume that render from its newest block state (start it again with the same CPUS and THREADS; the box
# not answering: one note to tt-buddy and Quad, then the pair on the host cores of yyz2-c21u08); the waiter or the
# block copy job (blockcopy) dead.
# Before: as of run 7675 (2026-12-15): yyz2-d30u08 is no longer ours, so
# nothing here names it. The calibration watch and the final step of run 7653 are stopped (they ran on that box);
# until they have a new home a render's end wakes the task.
# exit 0 (wake) when: a case has a FAILED file; a listed render job has ended or is dead or gone (detach check rc 0
# or 4) and its case has neither eps.json nor ENDED-SEEN in its rows folder; the per-forward copy job of run 7675 the chain chain1895d of run 7675 has ended (unless remake/CHAIN-SEEN is there);
# (author/copy1895a.sh) has ended; or the clock reaches the epoch $1.
# exit 1 while none of these. An ssh that fails counts as still running. The ex5 decodes run on yyz2-c31u02 since 11:13 PST
# 12-15 (ref-ex5-s45c, ref-ex5-s46c). While the calibration watch (calwatch) runs, a render's end wakes nothing: the watch
# calibrates it; the watch's end without a running final step, or the final step's end (finalwait), wakes.
ROOT=/home/smarton/fasth3/tt-metal
R=$ROOT/tt-project/state/runs
D=/mnt/raid/smarton/fasth3-t1895/detach
L=/home/smarton/fasth3/data/t1895-author/rows
TTP=$ROOT/tt-project/harness/bin/ttp
f=$(ls $L/*/FAILED 2>/dev/null | tr '\n' ' ')
if [ -n "$f" ]; then echo "task 1895: a calibration or render step failed: $f"; exit 0; fi
g=$(cat /home/smarton/fasth3/data/t1895-author/state/*/GONE 2>/dev/null | tr '\n' ';' | cut -c1-400)
if [ -n "$g" ]; then echo "task 1895: a render is gone, resume it from its newest block state: $g"; exit 0; fi
for j in blockwatch blockcopy; do
  timeout 40 "$TTP" detach --check "$R/7684/$j.rc" >/dev/null 2>&1; rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the job $j of run 7684 is dead (check rc $rc): start author/$j""1895.sh again"; exit 0; fi
done
# the calibration watch of run 7675 (author/calib1895c.sh watch, detached as calwatch): while it runs it calibrates each
# render that ends, so a render's end wakes no model run; its own end (all its cases done, or one failed) does.
timeout 40 "$TTP" detach --check "$R/7684/calwatch2.rc" >/dev/null 2>&1; cw=$?
timeout 40 "$TTP" detach --check "$R/7675/finalwait.rc" >/dev/null 2>&1; fw=$?
# the final step (author/final1895c.sh wait, detached as finalwait) runs once all six cases are calibrated: its end wakes.
if [ -e "$R/7675/finalwait.log" ] && [ $fw -ne 1 ] && [ $fw -ne 255 ] && [ $fw -ne 124 ]; then echo "task 1895: the final step of the author rows has ended (check rc $fw): read rows/final/FINAL.txt and finalwait.log, send the rows"; exit 0; fi
if [ -e "$R/7684/calwatch2.log" ] && [ $cw -ne 1 ] && [ $cw -ne 255 ] && [ $cw -ne 124 ]; then
  if [ $cw -ne 0 ] || [ $fw -ne 1 ]; then echo "task 1895: the calibration watch has ended (check rc $cw) and the final step does not run: read calwatch.log and rows/*/eps.json"; exit 0; fi
fi
gone=""
while read -r box run name case; do
  [ $cw -eq 1 ] && continue
  [ -e "$L/$case/eps.json" ] && continue
  [ -e "$L/$case/ENDED-SEEN" ] && continue
  timeout 40 "$TTP" detach --check --host "$box" --mirror "$R/$run" "$D/$name" >/dev/null 2>&1; rc=$?
  [ $rc -eq 4 ] && gone="$gone $name@$box(dead)"
  [ $rc -eq 0 ] && gone="$gone $name@$box(ended)"
done <<'LIST'
yyz2-c21u08 7653 ref-ex4-s46d ex4-s46
yyz2-d26u08 7684 ref-ex2-s45x ex2-s45
yyz2-d26u08 7684 ref-ex2-s46w ex2-s46
LIST
if [ -n "$gone" ]; then echo "task 1895: an author render job has ended or is dead:$gone"; exit 0; fi
timeout 40 "$TTP" detach --check "$R/7675/copy1895b.rc" >/dev/null 2>&1; rc=$?
# rc 0: every listed render has DONE and its states are here, nothing to do
if [ $rc -ne 0 ] && [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the per-forward copy job is dead (check rc $rc): start author/copy1895a.sh again"; exit 0; fi
if [ ! -e /home/smarton/fasth3/data/flash-sol/a-fl-acceptance/remake/CHAIN-SEEN ]; then   # the chain that makes the cohort clips again on yyz2-c21u08 (chain1895c.sh; note1895c.sh waits for it, notes ltx-rt-mac and sets CHAIN-SEEN when all 12 are equal)
  timeout 40 "$TTP" detach --check "$R/7675/note1895c.rc" >/dev/null 2>&1; rc=$?
  if [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the chain that makes the cohort clips again has ended and its note job too (check rc $rc), not all equal or not noted: read remake/*.check and the log of note1895c"; exit 0; fi
fi
if [ -n "$1" ] && [ "$(date +%s)" -ge "$1" ]; then echo "task 1895: time reached, read the renders"; exit 0; fi
echo "task 1895: waits on its own author fp32 renders (ex2 pair on yyz2-d26u08, ex4 s46 on yyz2-c21u08, ex5 s45 decode after the other project's window on yyz2-c31u02), their calibration watch and the final step"
exit 1
