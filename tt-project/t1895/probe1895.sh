#!/bin/bash
# Task 1895 wait probe (read only, model-free), as of run 7675 (2026-12-15): yyz2-d30u08 is no longer ours, so
# nothing here names it. The calibration watch and the final step of run 7653 are stopped (they ran on that box);
# until they have a new home a render's end wakes the task.
# exit 0 (wake) when: a case has a FAILED file; a listed render job has ended or is dead or gone (detach check rc 0
# or 4) and its case has neither eps.json nor ENDED-SEEN in its rows folder; the per-forward copy job of run 7675 the chain chain1895d of run 7675 has ended (unless remake/CHAIN-SEEN is there);
# (author/copy1895a.sh) has ended; or the clock reaches the epoch $1.
# exit 1 while none of these. An ssh that fails counts as still running. The ex5 pair on yyz2-c31u02 is not listed:
# its jobs died in Quad's power test with all six forwards saved, and its decodes restart on the coordinator's word
# that the box is free (that word wakes the task; $1 is the fallback).
ROOT=/home/smarton/fasth3/tt-metal
R=$ROOT/tt-project/state/runs
D=/mnt/raid/smarton/fasth3-t1895/detach
L=/home/smarton/fasth3/data/t1895-author/rows
TTP=$ROOT/tt-project/harness/bin/ttp
f=$(ls $L/*/FAILED 2>/dev/null | tr '\n' ' ')
if [ -n "$f" ]; then echo "task 1895: a calibration or render step failed: $f"; exit 0; fi
gone=""
while read -r box run name case; do
  [ -e "$L/$case/eps.json" ] && continue
  [ -e "$L/$case/ENDED-SEEN" ] && continue
  timeout 40 "$TTP" detach --check --host "$box" --mirror "$R/$run" "$D/$name" >/dev/null 2>&1; rc=$?
  [ $rc -eq 4 ] && gone="$gone $name@$box(dead)"
  [ $rc -eq 0 ] && gone="$gone $name@$box(ended)"
done <<'LIST'
yyz2-c21u08 7653 ref-ex4-s46d ex4-s46
yyz2-d26u08 7675 ref-ex2-s45u ex2-s45
yyz2-d26u08 7675 ref-ex2-s46u ex2-s46
LIST
if [ -n "$gone" ]; then echo "task 1895: an author render job has ended or is dead:$gone"; exit 0; fi
timeout 40 "$TTP" detach --check "$R/7675/copy1895b.rc" >/dev/null 2>&1; rc=$?
if [ $rc -eq 0 ] || [ $rc -eq 4 ]; then echo "task 1895: the per-forward copy job has ended (check rc $rc)"; exit 0; fi
if [ ! -e /home/smarton/fasth3/data/flash-sol/a-fl-acceptance/remake/CHAIN-SEEN ]; then   # the chain that makes the cohort clips again on yyz2-c21u08 (chain1895c.sh; note1895c.sh waits for it, notes ltx-rt-mac and sets CHAIN-SEEN when all 12 are equal)
  timeout 40 "$TTP" detach --check "$R/7675/note1895c.rc" >/dev/null 2>&1; rc=$?
  if [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the chain that makes the cohort clips again has ended and its note job too (check rc $rc), not all equal or not noted: read remake/*.check and the log of note1895c"; exit 0; fi
fi
if [ -n "$1" ] && [ "$(date +%s)" -ge "$1" ]; then echo "task 1895: time reached, read the renders"; exit 0; fi
echo "task 1895: waits on its own author fp32 renders (ex2 pair on yyz2-d26u08, ex4 s46 on yyz2-c21u08) and on the free word for yyz2-c31u02 (ex5 decodes)"
exit 1
