#!/bin/bash
# run1623.sh <commit> <budget s, at most 550>|check <plan> [<arms, default "flasho10 flashofp10">]
# TASK 1623 COPY of t1577/run1577c.sh (changes: D, the arms, the output folder Q3; an arm keeps its done file under Q3).
# One blx04 broker job for the camera-hold check (update of 20:13 PST 12-08): the plan's clips once per arm, each arm
# in its own process (its own model load: the arms' switches are read when the model is built), arm O first, then
# the fp32 attention arm (flashofp10: arm O with fp32 accumulation on the attention op, task 1608's arm). An arm whose plan is kept (clips/<arm>/done) is skipped, so a second job resumes where the first stopped.
# exit: 0 every arm kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; BUDGET=${2:?budget}; PLAN=${3:?plan}; ARMS=${4:-flasho10 flashofp10}
START=$(date +%s); D=/home/smarton/fasth3/tt-metal/tt-project/t1623; Q=/home/smarton/fasth3/data/t1623
[ "$BUDGET" = check ] || [ "$BUDGET" -le 550 ] || { echo "T1623_INPUT budget $BUDGET over 550"; exit 2; }
rc=0
for arm in $ARMS; do
  if [ "$BUDGET" = check ]; then bash $D/arm1623.sh $SHA $arm check "$PLAN" || exit $?; continue; fi
  [ ! -e $Q/clips/$arm/done ] || { echo "T1623 $arm: plan already kept"; continue; }
  left=$((START + BUDGET - $(date +%s)))
  [ $left -ge 150 ] || { echo "T1623 $arm: $left s left: resumable"; rc=7; break; }
  bash $D/arm1623.sh $SHA $arm $left "$PLAN"; rc=$?
  [ $rc = 0 ] || break
done
exit $rc
