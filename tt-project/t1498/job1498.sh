#!/bin/bash
# job1498.sh <commit> <budget s, at most 570>|check <plan>
# One blx04 broker job of task 1498, three processes as blocks (MINIMAX_H3_TO_OUT_ROW_PARALLEL is read when the
# transformer is built, so each switch of the key costs a pipeline load and a warm clip, about 100 s; the coordinator's
# update of 03:06 PST 12-08 asks for base and arm interleaved, and three blocks are what one 600 s job holds):
#   flashun1  base, the key not in the environment
#   flashrp1  arm,  key = 1
#   flashun2  base again (as far as the clock allows; it brackets the arm against a drift of the host)
# The same plan from the same noise in each. A clip whose mp4 exists is skipped and a block whose timed clips are all
# kept starts no process, so a job after a preempt renders only what is left. Host load (uptime) at start and end.
# exit: 0 the first two blocks kept (the third as far as it got), 7 stopped by the clock or a signal before that
# (resumable), 6 a test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; BUDGET=${2:-570}; PLAN=${3:?plan}
START=$(date +%s); D=/home/smarton/fasth3/tt-metal/tt-project/t1498; Q=/home/smarton/fasth3/data/t1498
if [ "$BUDGET" = check ]; then
  rc=0; for l in flashun1 flashrp1 flashun2; do bash $D/run1498.sh $SHA $l check "$PLAN" - || rc=$?; done; exit $rc
fi
[ "$BUDGET" -le 570 ] || { echo "T1205_INPUT budget $BUDGET over 570"; exit 2; }
up() { echo "T1498 uptime $1: $(uptime | sed 's/^ *//')"; echo "${TT_DEVICE_MCP_JOB_TAG%%-*} $1 $(date +%s) $(cut -d' ' -f1-3 /proc/loadavg)" >> $Q/out/uptime.txt; }
kept() {  # every timed clip of the plan has its mp4 under the label
  local l=$1 t
  for t in $(echo "$PLAN" | tr ',' ' '); do
    case $t in w*) continue ;; esac
    [ -e "$Q/out/$l/$l-$t.mp4" ] || return 1
  done
  return 0
}
mkdir -p $Q/out; up start
rc=0
for l in flashun1 flashrp1; do
  if kept $l; then echo "T1498 block $l: kept already"; continue; fi
  left=$((START + BUDGET - $(date +%s)))
  if [ $left -lt 190 ]; then echo "T1498 $left s left before block $l: resumable"; rc=7; break; fi
  bash $D/run1498.sh $SHA $l $left "$PLAN" -; r=$?
  case $r in 0) ;; 7) rc=7; break ;; *) echo "T1498 block $l rc=$r: the job stops"; up end; exit $r ;; esac
done
if [ $rc = 0 ]; then
  echo "T1498 base and arm blocks kept"
  if kept flashun2; then echo "T1498 block flashun2: kept already"; else
    left=$((START + BUDGET - $(date +%s)))
    if [ $left -lt 190 ]; then echo "T1498 $left s left: no second base block in this job"; else
      bash $D/run1498.sh $SHA flashun2 $left "$PLAN" -; r=$?
      case $r in 0) echo "T1498 second base block kept" ;; 7) echo "T1498 second base block stopped by the clock, kept as far as it got" ;; *) echo "T1498 block flashun2 rc=$r"; rc=$r ;; esac
    fi
  fi
fi
up end
exit $rc
