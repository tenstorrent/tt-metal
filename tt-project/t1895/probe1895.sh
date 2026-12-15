#!/bin/bash
# Task 1895 wait probe (read only, model-free). Two detached jobs of run 7653 on the project host do the model-free
# steps: calib-watch3 (author/calib1895a.sh) calibrates each author render that ends well, and final-wait
# (author/final1895a.sh) then freezes the author addendum over all six controls and makes the six case records.
# So a render's good end alone does not wake.
# exit 0 (wake) when: final-wait has ended or is gone (rows/final/FINAL.txt, or its STOP line); the watch has ended
# before all six controls are here; a case has a FAILED file; a render job is dead or gone (detach check rc 4: a
# reboot, a pause, an error); or the clock reaches the epoch $1.
# exit 1 while none of these. An ssh that fails counts as still running.
ROOT=/home/smarton/fasth3/tt-metal
R=$ROOT/tt-project/state/runs
D=/mnt/raid/smarton/fasth3-t1895/detach
L=/home/smarton/fasth3/data/t1895-author/rows
TTP=$ROOT/tt-project/harness/bin/ttp
f=$(ls $L/*/FAILED 2>/dev/null | tr '\n' ' ')
if [ -n "$f" ]; then echo "task 1895: a calibration or render step failed: $f"; exit 0; fi
timeout 40 "$TTP" detach --check "$R/7653/final-wait.rc" >/dev/null 2>&1; rc=$?
if [ $rc -eq 0 ] || [ $rc -eq 4 ]; then echo "task 1895: the final step has ended (check rc $rc): $(ls $L/final/FINAL.txt 2>/dev/null | wc -l) FINAL.txt, $(ls $L/ex*/eps.json 2>/dev/null | wc -l) of 6 controls calibrated"; exit 0; fi
n=$(ls $L/ex*/eps.json 2>/dev/null | wc -l)
timeout 40 "$TTP" detach --check "$R/7653/calib-watch3.rc" >/dev/null 2>&1; rc=$?
if [ "$n" -lt 6 ] && { [ $rc -eq 0 ] || [ $rc -eq 4 ]; }; then echo "task 1895: the calibration watch has ended (check rc $rc) with $n of 6 controls calibrated"; exit 0; fi
dead=""
while read -r box run name case; do
  [ -e "$L/$case/eps.json" ] && continue
  timeout 40 "$TTP" detach --check --host "$box" --mirror "$R/$run" "$D/$name" >/dev/null 2>&1
  [ $? -eq 4 ] && dead="$dead $name@$box"
done <<'LIST'
yyz2-c21u08 7653 ref-ex4-s46d ex4-s46
yyz2-d30u08 7658 ref-ex2-s45s ex2-s45
yyz2-d30u08 7658 ref-ex2-s46s ex2-s46
yyz2-c31u02 7447 ref-ex5-s45b ex5-s45
yyz2-c31u02 7447 ref-ex5-s46b ex5-s46
LIST
if [ -n "$dead" ]; then echo "task 1895: an author render job is dead or gone:$dead"; exit 0; fi
if [ -n "$1" ] && [ "$(date +%s)" -ge "$1" ]; then echo "task 1895: time reached, read the renders"; exit 0; fi
echo "task 1895: waits on its own author fp32 renders, their calibration watch and the final rows step (ex5 pair on yyz2-c31u02, ex2 pair on yyz2-d30u08, ex4 s46 on yyz2-c21u08)"
exit 1
