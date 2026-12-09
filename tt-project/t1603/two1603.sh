#!/bin/bash
# two1603.sh <commit> <flashon label> <plan>: both arms of one pair in ONE blx04 broker job of at most 600 s (the
# Update of 23:25 PST 12-08, follow-up of task 1574: one 10 s text clip at 768x1344, seed 44, Flash's own rung 73728
# on and off from the same noise). run1603.sh once per label, each with its own model load and warm-up clip: first
# the flashon label (served keys, rung on), then the flashoff label of the same name (MINIMAX_H3_AGMM_TABLE_FLOOR=0 at
# load). An arm whose row clips are all kept is not rendered again (a second job only renders what is left).
# The first arm gets TWO1603_B1 seconds (300), the second what is left of 570.
# exit: 0 both plans kept, 7 stopped by the clock or a signal (resumable), 6 a test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; ON=${2:?flashon label}; PLAN=${3:?plan}
case $ON in flashon-*) OFF=flashoff-${ON#flashon-} ;; *) echo "T1205_INPUT two1603: $ON is no flashon label"; exit 2 ;; esac
START=$(date +%s); D=$(cd "$(dirname "$0")" && pwd); Q=/home/smarton/fasth3/data/t1526
kept() { local t; for t in $(echo "$PLAN" | tr ',' ' '); do case $t in w*) continue ;; esac; [ -e $Q/out/$1/$1-$t.json ] || return 1; done; return 0; }
rc=0
for L in $ON $OFF; do
  if kept $L; then echo "T1205 two1603: $L has its row clips, not rendered again"; continue; fi
  left=$((570 - ($(date +%s) - START)))
  [ $L != $ON ] || [ $left -le ${TWO1603_B1:-300} ] || left=${TWO1603_B1:-300}
  [ $left -ge 160 ] || { echo "T1205 two1603: $left s left before $L: resumable"; rc=7; break; }
  echo "T1205 two1603: arm $L, budget $left s"
  bash $D/run1603.sh $SHA $L $left "$PLAN" - || { rc=$?; echo "T1205 two1603: arm $L ended rc=$rc"; break; }
done
[ $rc != 0 ] || echo "T1205 two1603: ok ($ON, $OFF)"
exit $rc
