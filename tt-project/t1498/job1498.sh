#!/bin/bash
# job1498.sh <commit> <budget s, at most 570>|check <plan>
# One blx04 broker job of task 1498, two processes (MINIMAX_H3_TO_OUT_ROW_PARALLEL is read when the transformer is
# built): the SET arm as a block (run1498.sh label flashrp1, key = 1), then the UNSET arm (flashun1, key not in the
# environment), the same plan from the same noise. A clip whose mp4 exists is skipped, and an arm whose timed clips are
# all kept starts no process, so a second job renders only what is left.
# exit: 0 both arms kept, 7 stopped by the clock or a signal (resumable), 6 a test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; BUDGET=${2:-570}; PLAN=${3:?plan}
START=$(date +%s); D=/home/smarton/fasth3/tt-metal/tt-project/t1498; Q=/home/smarton/fasth3/data/t1498
if [ "$BUDGET" = check ]; then
  rc=0; for l in flashrp1 flashun1; do bash $D/run1498.sh $SHA $l check "$PLAN" - || rc=$?; done; exit $rc
fi
[ "$BUDGET" -le 570 ] || { echo "T1205_INPUT budget $BUDGET over 570"; exit 2; }
kept() {  # every timed clip of the plan has its mp4 under the label
  local l=$1 t
  for t in $(echo "$PLAN" | tr ',' ' '); do
    case $t in w*) continue ;; esac
    [ -e "$Q/out/$l/$l-$t.mp4" ] || return 1
  done
  return 0
}
rc=0
if kept flashrp1; then echo "T1498 arm SET (flashrp1): kept already"; else
  b=$BUDGET; kept flashun1 || b=$((BUDGET - 250))  # leave the UNSET arm 250 s of this job
  bash $D/run1498.sh $SHA flashrp1 $b "$PLAN" -; r=$?
  case $r in 0) ;; 7) rc=7 ;; *) echo "T1498 arm SET rc=$r: the job stops"; exit $r ;; esac
fi
if kept flashun1; then echo "T1498 arm UNSET (flashun1): kept already"; else
  left=$((START + BUDGET - $(date +%s)))
  if [ $left -lt 200 ]; then echo "T1498 $left s left before the UNSET arm: resumable"; rc=7; else
    bash $D/run1498.sh $SHA flashun1 $left "$PLAN" -; r=$?
    case $r in 0) ;; 7) rc=7 ;; *) echo "T1498 arm UNSET rc=$r"; exit $r ;; esac
  fi
fi
[ $rc != 0 ] || echo "T1498 both arms kept"
exit $rc
